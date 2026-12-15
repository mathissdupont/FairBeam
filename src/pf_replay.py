"""Replay the recorded ENG401 channels with the supplied MATLAB physical model."""
from __future__ import annotations

import json
import platform
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.pf_sus import TEST_ORDER, PFPredictor, PFTable, export_indices, file_hash, read_pf_csv

# sunum/sources/dataset_generation.m, sections 1 and 4-5
K, M = 10, 4
POWER, NOISE, ALPHA, WINDOW = 10.0, 1.0, 0.50, 50
METHODS = ("round_robin", "sus", "pf_sus", "ml_recorded", "ml_closed", "hybrid", "max_pf", "max_rate")
ALL_GROUPS = np.array(list(combinations(range(K), M)))
SHORTLIST_GROUPS = np.array(list(combinations(range(6), M)))


def channels(X: np.ndarray) -> np.ndarray:
    """MATLAB H(:) stacks columns of the K x M matrix."""
    h = (X[:, :40] + 1j * X[:, 40:80]).reshape(-1, M, K).transpose(0, 2, 1)
    if not np.allclose(np.linalg.norm(h, axis=2), X[:, 80:90], rtol=1e-9, atol=1e-11):
        raise ValueError("Kanal normları MATLAB H(:) sırasıyla uyuşmuyor.")
    return h


def sus(h: np.ndarray, history: np.ndarray | None = None) -> np.ndarray:
    """Modified Gram-Schmidt, with the same empty-pool fallback as run_sus."""
    norms = np.linalg.norm(h, axis=1)
    residual = h.copy()
    available = np.ones(K, dtype=bool)
    candidates = available.copy()
    users = []
    for step in range(M):
        if not candidates.any():
            candidates = available.copy()
        score = np.sum(np.abs(residual) ** 2, axis=1)
        if history is not None:
            score = np.log2(1 + POWER * score / (M * NOISE)) / np.maximum(history, 1e-6)
        user = np.argmax(np.where(candidates, score, -np.inf))
        users.append(user)
        if step + 1 < M:
            available[user] = False
            q = residual[user] / (np.linalg.norm(residual[user]) + 1e-12)
            residual -= (residual @ q.conj())[:, None] * q
            candidates &= available & (np.abs(h @ q.conj()) / (norms + 1e-12) < ALPHA)
    return np.array(users)


def group_rates(h: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Normalized near-ZF beams followed by water-filling over active streams."""
    g = h[groups]
    gram = g @ g.conj().swapaxes(-1, -2) + 1e-12 * np.eye(M)
    # Rows of solve(gram, g) are conjugate-transposed columns of W0.
    inverse_gain = NOISE * np.sum(np.abs(np.linalg.solve(gram, g)) ** 2, axis=-1)
    if not np.isfinite(inverse_gain).all() or (inverse_gain <= 0).any():
        raise ValueError("Geçersiz ZF kanal kazancı.")
    # Sorting thresholds is equivalent to dropping the weakest inactive stream.
    floors = np.sort(inverse_gain)
    level = np.min((POWER + np.cumsum(floors, axis=-1)) / np.arange(1, M + 1),
                   axis=-1, keepdims=True)
    power = np.maximum(0, level - inverse_gain)
    return np.log2(1 + power / inverse_gain)


def best_group(groups: np.ndarray, throughputs: np.ndarray, history: np.ndarray | None = None) -> np.ndarray:
    """Exact one-slot optimum within groups under the fixed power allocator."""
    scores = throughputs if history is None else throughputs / np.maximum(history[groups], 1e-6)
    return groups[np.argmax(scores.sum(axis=1))]


def metrics(service: np.ndarray) -> dict:
    means = service.mean(axis=0)
    return dict(sum_rate=float(means.sum()), jain=float(means.sum() ** 2 / (K * (means @ means) + 1e-12)),
                min_user=float(means.min()), mean_user_rates=means.tolist())


def online_choice(predictor: PFPredictor, h: np.ndarray, history: np.ndarray, hybrid=False) -> np.ndarray:
    features = np.concatenate((h.real.T.ravel(), h.imag.T.ravel(), np.linalg.norm(h, axis=1), history))
    if not hybrid:
        return predictor.predict(features[None, :])[0]
    scores = predictor.predict_proba(predictor.transform(features[None, :]))[0]
    shortlist = np.sort(np.argsort(-scores, kind="stable")[:6])
    groups = shortlist[SHORTLIST_GROUPS]
    return best_group(groups, group_rates(h, groups), history)


def replay(table: PFTable, predictor: PFPredictor, recorded: np.ndarray) -> tuple[dict, dict]:
    h_all = channels(table.X)
    if not np.array_equal(predictor.predict(table.X), recorded):
        raise ValueError("Kayıtlı tahmin sırası veya modeli uyuşmuyor.")
    service = {name: np.zeros((len(h_all), K)) for name in METHODS}
    choices = {name: np.empty_like(recorded) for name in ("ml_closed", "hybrid", "max_pf", "max_rate")}
    initial = table.X[0, 90:]
    histories = {name: initial.copy() for name in ("ml_closed", "hybrid", "max_pf")}
    elapsed = {name: [] for name in ("pf_sus", "ml_closed", "hybrid", "max_pf")}
    for _ in range(10):
        sus(h_all[0], initial)
        online_choice(predictor, h_all[0], initial)
        online_choice(predictor, h_all[0], initial, hybrid=True)
        best_group(ALL_GROUPS, group_rates(h_all[0], ALL_GROUPS), initial)
    for t, h in enumerate(h_all):
        ref_history = table.X[t, 90:]
        start = perf_counter_ns()
        reference = sus(h, ref_history)
        elapsed["pf_sus"].append(perf_counter_ns() - start)
        if not np.array_equal(np.sort(reference), np.flatnonzero(table.Y[t])):
            raise ValueError(f"Slot {t+1}: PF-SUS etiketi yeniden üretilemedi.")
        start = perf_counter_ns()
        choice = online_choice(predictor, h, histories["ml_closed"])
        elapsed["ml_closed"].append(perf_counter_ns() - start)
        start = perf_counter_ns()
        hybrid = online_choice(predictor, h, histories["hybrid"], hybrid=True)
        elapsed["hybrid"].append(perf_counter_ns() - start)
        start = perf_counter_ns()
        candidates = group_rates(h, ALL_GROUPS)
        optimal_pf = best_group(ALL_GROUPS, candidates, histories["max_pf"])
        elapsed["max_pf"].append(perf_counter_ns() - start)
        groups = dict(round_robin=(t * M + np.arange(M)) % K, sus=sus(h),
                      pf_sus=reference, ml_recorded=recorded[t], ml_closed=choice, hybrid=hybrid,
                      max_pf=optimal_pf, max_rate=best_group(ALL_GROUPS, candidates))
        delivered = group_rates(h, np.stack(list(groups.values())))
        for (name, users), values in zip(groups.items(), delivered):
            service[name][t, users] = values
            if name in choices:
                choices[name][t] = users
            if name in histories:
                histories[name] = (1 - 1 / WINDOW) * histories[name] + service[name][t] / WINDOW
    # Check all available reference state transitions, including unserved users.
    expected = (1 - 1 / WINDOW) * table.X[:-1, 90:] + service["pf_sus"][:-1] / WINDOW
    error = float(np.max(np.abs(expected - table.X[1:, 90:])))
    if not np.isfinite(error) or error > 1e-7:
        raise ValueError(f"PF-SUS hız geçmişi tutarsız. En büyük hata {error:.3g}")
    timings = {name: dict(median_us=float(np.median(times) / 1000),
                          p95_us=float(np.percentile(times, 95) / 1000)) for name, times in elapsed.items()}
    results = {name: metrics(values) for name, values in service.items()}
    for row in results.values():
        row["rate_gap_percent"] = 100 * (1 - row["sum_rate"] / results["max_rate"]["sum_rate"])
    return dict(slots=len(h_all), verified_labels=len(h_all), max_history_error=error,
                methods=results, single_slot=timings, source_sha256=table.sha256), choices


def evaluate_bundle(bundle: str | Path, out: str | Path) -> dict:
    bundle, out = Path(bundle), Path(out)
    checkpoint = bundle / "model/model.pt"
    predictor = PFPredictor(checkpoint)
    manifest = json.loads((bundle / "teslim/teslim_manifest.json").read_text(encoding="utf-8"))
    if file_hash(bundle / "inputs/train_PF_SUS.csv") != predictor.metadata["source_sha256"]:
        raise ValueError("Eğitim verisi ile model eşleşmiyor.")
    report = dict(power=POWER, noise=NOISE, alpha=ALPHA, window=WINDOW,
                  checkpoint_sha256=file_hash(checkpoint), tests={},
                  timing="Single-slot decision from H and history, 10 warmups. Includes group scoring. Excludes post-selection service, history update and I/O.",
                  objectives=dict(max_rate="max sum(r)", max_pf="max sum(r / max(T_avg, 1e-6))",
                                  hybrid="max_pf among 15 groups from the six highest MLP scores"),
                  environment=dict(cpu=platform.processor(), python=platform.python_version(),
                                   torch=str(torch.__version__), numpy=np.__version__, threads=1))
    predictions = {}
    with threadpool_limits(limits=1):
        for tag, filename in TEST_ORDER:
            table = read_pf_csv(bundle / "inputs" / filename, 1500)
            path = bundle / "teslim" / f"ml_pred_{tag}.csv"
            if (table.sha256 != manifest["source_files"][tag]["sha256"] or
                    file_hash(path) != manifest["predictions"][path.name]["sha256"]):
                raise ValueError(f"{tag}: kaynak veya tahmin dosyası manifestle uyuşmuyor.")
            recorded = np.loadtxt(path, delimiter=",", dtype=int, ndmin=2) - 1
            report["tests"][tag], predictions[tag] = replay(table, predictor, recorded)
    out.mkdir(parents=True, exist_ok=True)
    for tag, methods in predictions.items():
        for name, users in methods.items():
            export_indices(out / f"{name}_{tag}.csv", users)
    (out / "replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
