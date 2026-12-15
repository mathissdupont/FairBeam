"""Explicit reference simulation: iid Rayleigh, perfect CSI, column-normalized ZF.

This optional model does not replace the EEE evaluator. Results are tagged
synthetic_simulation and are valid only under the recorded assumptions.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from itertools import combinations
from pathlib import Path
from typing import Callable

import numpy as np

from src.config import Config
from src.data import Dataset, integer, save_dataset

RANK_TOL = 1e-10
SUS_ALPHA = .4
MAX_SUBSETS = 100_000
MODEL_VERSION = "iid-rayleigh-zf-unit-columns-equal-stream-power-v1"


def zf_gains(channels: np.ndarray) -> np.ndarray:
    """Accept [..., streams, antennas]; return [..., streams] unit-power gains.

    W = H^H (H H^H)^-1; normalize each W column to unit norm.
    A rank-deficient/ill-conditioned group is infeasible and yields zero gains.
    """
    H = np.asarray(channels, dtype=np.complex128)
    if H.ndim < 2 or not np.isfinite(H).all():
        raise ValueError("ZF kanalı sonlu ve en az iki boyutlu olmalı.")
    streams, antennas = H.shape[-2:]
    if streams < 1 or streams > antennas:
        raise ValueError("ZF için 1 <= kullanıcı sayısı <= anten sayısı olmalı.")
    flat = H.reshape(-1, streams, antennas)
    gram = flat @ flat.conj().swapaxes(-1, -2)
    eigenvalues = np.linalg.eigvalsh(gram)
    valid = eigenvalues[:, 0] > RANK_TOL * np.maximum(eigenvalues[:, -1], np.finfo(float).tiny)
    gains = np.zeros((len(flat), streams))
    if valid.any():
        inverse = np.linalg.inv(gram[valid])
        diagonal = np.diagonal(inverse, axis1=-2, axis2=-1).real
        gains[valid] = 1 / diagonal
    return gains.reshape(H.shape[:-2] + (streams,))


def rate_from_gains(gains: np.ndarray, snr_db: float) -> np.ndarray:
    if not np.isfinite(snr_db) or not -100 <= snr_db <= 100:
        raise ValueError("Simülasyon SNR değeri -100..100 dB aralığında olmalı.")
    streams = gains.shape[-1]
    rho = 10 ** (snr_db / 10)
    return np.log2(1 + (rho / streams) * gains).sum(axis=-1)


def simulation_sum_rate(H: np.ndarray, selected_users: list[int], snr_db: float,
                         config: Config) -> float:
    H = np.asarray(H, dtype=np.complex128)
    users = [integer(x, "Kullanıcı") for x in selected_users]
    if H.shape != (config.K, config.M) or len(users) != config.S or len(set(users)) != config.S:
        raise ValueError("Simülasyon H boyutu veya kullanıcı sayısı geçersiz.")
    if any(x < 0 or x >= config.K for x in users):
        raise ValueError("Simülasyon kullanıcı indeksleri 0..K-1 arasında olmalı.")
    return float(rate_from_gains(zf_gains(H[users]), snr_db))


def subset_array(K: int, S: int) -> np.ndarray:
    count = math.comb(K, S)
    if count > MAX_SUBSETS:
        raise ValueError(f"Exhaustive Search {count:,} kombinasyon gerektiriyor; sınır {MAX_SUBSETS:,}. K/S değerlerini küçültün.")
    return np.array(list(combinations(range(K), S)), dtype=np.int64)


def exhaustive_users(H: np.ndarray, snr_db: float, S: int) -> list[int]:
    subsets = subset_array(len(H), S)
    rates = rate_from_gains(zf_gains(H[subsets]), snr_db)
    return subsets[int(np.argmax(rates))].tolist()


def greedy_users(H: np.ndarray, snr_db: float, S: int) -> list[int]:
    selected: list[int] = []
    for _ in range(S):
        candidates = [selected + [u] for u in range(len(H)) if u not in selected]
        rates = rate_from_gains(zf_gains(H[np.asarray(candidates)]), snr_db)
        selected = candidates[int(np.argmax(rates))]
    return sorted(selected)


def sus_users(H: np.ndarray, S: int, alpha: float = SUS_ALPHA) -> list[int]:
    """Gram-Schmidt SUS variant with explicit threshold-relaxation fallback.

    At each step choose the largest residual norm among candidates satisfying
    |h_i q_j^H|/||h_i|| <= alpha for every chosen orthonormal direction.
    If fewer candidates remain, relax the filter to fill exactly S streams.
    """
    if not 0 < alpha < 1:
        raise ValueError("SUS alpha 0 ile 1 arasında olmalı.")
    selected: list[int] = []
    basis: list[np.ndarray] = []
    for _ in range(S):
        remaining = [u for u in range(len(H)) if u not in selected]
        residuals, eligible = [], []
        for u in remaining:
            residual = H[u].copy()
            norm = np.linalg.norm(H[u])
            passes = True
            for direction in basis:
                coefficient = np.vdot(direction, H[u])
                passes &= abs(coefficient) <= alpha * norm
                residual -= np.vdot(direction, residual) * direction
            residuals.append(residual)
            eligible.append(passes)
        positions = [i for i, passes in enumerate(eligible) if passes] or list(range(len(remaining)))
        pos = max(positions, key=lambda i: float(np.vdot(residuals[i], residuals[i]).real))
        selected.append(remaining[pos])
        residual = residuals[pos]
        if np.linalg.norm(residual) > 1e-12:
            basis.append(residual / np.linalg.norm(residual))
    return sorted(selected)


def simulated_dataset(config: Config, groups: int = 2000,
                       snr_levels: tuple[float, ...] = (0., 5., 10., 15., 20.),
                       progress: Callable[[str], None] | None = None) -> Dataset:
    if type(groups) is not int or groups < 7:
        raise ValueError("En az 7 bağımsız simülasyon grubu gerekli.")
    levels = np.asarray(snr_levels, dtype=float)
    if levels.ndim != 1 or not len(levels) or not np.isfinite(levels).all() or len(np.unique(levels)) != len(levels) or (np.abs(levels) > 100).any():
        raise ValueError("SNR listesi -100..100 dB aralığında farklı, sonlu sayılar içermeli.")
    subsets = subset_array(config.K, config.S)
    rng = np.random.default_rng(config.seed)
    base = (rng.normal(size=(groups, config.K, config.M)) +
            1j * rng.normal(size=(groups, config.K, config.M))) / np.sqrt(2)
    H = np.repeat(base, len(levels), axis=0)
    n = len(H)
    mask = np.zeros((n, config.K), dtype=np.float32)
    rates = np.empty(n)
    for g in range(groups):
        gains = zf_gains(base[g][subsets])
        for j, snr in enumerate(levels):
            candidate_rates = rate_from_gains(gains, float(snr))
            best = int(np.argmax(candidate_rates))
            i = g * len(levels) + j
            mask[i, subsets[best]] = 1
            rates[i] = candidate_rates[best]
        if progress and (g + 1) % max(1, groups // 10) == 0:
            progress(f"Rayleigh + ZF etiketleri: {g + 1}/{groups} grup · {len(subsets)} kombinasyon/grup/SNR")
    prefix = f"rayleigh-s{config.seed}-m{config.M}-k{config.K}-s{config.S}"
    group_ids = [f"{prefix}-g{g:05d}" for g in range(groups)]
    return Dataset(H, np.tile(levels, groups),
                   np.array([f"{group}-snr{j}" for group in group_ids for j in range(len(levels))]),
                   np.repeat(group_ids, len(levels)), config, mask, rates,
                   np.full(n, "Exhaustive Search"), "synthetic_simulation")


def write_simulated_dataset(config: Config, directory: str | Path, groups: int = 2000,
                             snr_levels: tuple[float, ...] = (0., 5., 10., 15., 20.),
                             progress: Callable[[str], None] | None = None) -> Dataset:
    data = simulated_dataset(config, groups, snr_levels, progress)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_dataset(data, directory / "wireless_simulation.npz")
    save_dataset(data, directory / "wireless_simulation.csv")
    metadata = dict(provenance=data.provenance, model_version=MODEL_VERSION, config=config.to_dict(),
                    independent_groups=groups, samples=len(data.H), snr_db=list(snr_levels),
                    dataset_file="wireless_simulation.npz", fingerprint=data.fingerprint(),
                    assumptions={"channel": "iid CN(0,1), flat Rayleigh; one receive antenna per user",
                                 "channel_knowledge": "perfect CSI", "noise_variance": 1.0,
                                 "snr_definition": "total transmitted power / noise variance",
                                 "precoder": "W=H^H(H H^H)^-1; each column normalized to unit norm",
                                 "power_allocation": "P_total/S per active stream; Gaussian signaling",
                                 "rate": "sum(log2(1 + (10^(SNR_dB/10)/S)/diag(inv(H H^H))))",
                                 "label": "best of every size-S subset, under the stated ZF and equal-power model",
                                 "rank_policy": f"min_eigenvalue(Gram) <= {RANK_TOL}*max_eigenvalue: infeasible, rate=0",
                                 "excluded": "path loss, shadowing, spatial correlation, CSI error, intercell interference, coding overhead",
                                 "sus_variant": f"Gram-Schmidt, alpha={SUS_ALPHA}; relax filter if needed to fill S users"},
                    sources=["https://pmc.ncbi.nlm.nih.gov/articles/PMC3915497/",
                             "https://link.springer.com/article/10.1186/1687-6180-2014-85"],
                    validation="Sentetik referans simülasyon; EEE fiziksel varsayımları henüz onaylamadı.")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def simulation_results(data: Dataset, predictor, path: str | Path,
                        progress: Callable[[str], None] | None = None) -> None:
    from src.evaluation import ALGORITHMS, RESULT_COLUMNS
    from src.training import machine_id
    if data.provenance != "synthetic_simulation":
        raise ValueError("Bu evaluator yalnız etiketli sentetik simülasyon verisi için kullanılabilir.")
    predictions = predictor.predict(data)
    rows = []
    # Warm the linear algebra backend; channel-dependent work is recomputed inside timers.
    zf_gains(data.H[0, :data.config.S])
    for i, p in enumerate(predictions):
        H, snr = data.H[i], float(data.snr_db[i])
        for algorithm in ALGORITHMS:
            if algorithm == "MLP User Selection":
                users, elapsed = p["selected_users"], p["selection_time_ms"]
            else:
                start = time.perf_counter_ns()
                if algorithm == "Random Selection":
                    # Per-scenario seed makes the baseline independent of evaluation order.
                    seed = int.from_bytes(hashlib.sha256(f"{data.config.seed}:{p['sample_id']}".encode()).digest()[:8], "little")
                    users = sorted(np.random.default_rng(seed).choice(data.config.K, data.config.S, replace=False).tolist())
                elif algorithm == "Strongest Channel First":
                    users = sorted(np.argsort(-np.sum(np.abs(H) ** 2, axis=1), kind="stable")[:data.config.S].tolist())
                elif algorithm == "Greedy Selection":
                    users = greedy_users(H, snr, data.config.S)
                elif algorithm == "SUS":
                    users = sus_users(H, data.config.S)
                else:
                    users = exhaustive_users(H, snr, data.config.S)
                elapsed = (time.perf_counter_ns() - start) / 1e6
            rows.append(dict(sample_id=p["sample_id"], scenario_hash=p["scenario_hash"], algorithm=algorithm,
                             selected_users=";".join(str(u + 1) for u in users),
                             sum_rate=simulation_sum_rate(H, users, snr, data.config),
                             selection_time_ms=elapsed, machine_id=machine_id()))
        if progress and (i + 1) % max(1, len(predictions) // 5) == 0:
            progress(f"Ortak test kümesinde karşılaştırma: {i + 1}/{len(predictions)} senaryo")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def build_simulation(config: Config, directory: str | Path = "outputs/simulation", groups: int = 2000,
                      snr_levels: tuple[float, ...] = (0., 5., 10., 15., 20.),
                      progress: Callable[[str], None] | None = None) -> dict:
    from src.evaluation import evaluate, export_requests
    from src.plots import render_plots
    from src.training import Predictor, train
    from src.visuals import export_visuals, snr_figure
    directory = Path(directory)
    data = write_simulated_dataset(config, directory / "data", groups, snr_levels, progress)
    training = train(data, config, directory / "model", progress)
    predictor = Predictor(directory / "model/model.pt")
    test = predictor.test_data(data)
    export_requests(test, predictor.predict(test), directory / "eee")
    results_path = directory / "evaluation/simulation_results.csv"
    simulation_results(test, predictor, results_path, progress)
    report = evaluate(data, predictor, directory / "evaluation", results_path)
    render_plots(report, training["history"], directory / "evaluation/plots")
    predictions = predictor.predict(test)
    export_visuals(test, directory / "visuals", predictions[0], training["history"], report)
    figure = snr_figure(report, data.provenance)
    figure.savefig(directory / "visuals/sum_rate_vs_snr.png", dpi=160)
    summary = dict(provenance=data.provenance, samples=len(data.H), independent_groups=groups,
                   test_samples=len(test.H), model=str(directory / "model/model.pt"),
                   data=str(directory / "data/wireless_simulation.npz"),
                   ml_metrics=report["algorithms"][-1], model_version=MODEL_VERSION,
                   note="Sentetik Rayleigh/ZF simülasyonu; optimum ve metrikler yalnız belirtilen varsayımlar için geçerlidir.")
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
