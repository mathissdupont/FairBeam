"""Learnable numerical demo; deliberately separate from EEE physical models."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from src.config import Config
from src.data import Dataset, save_dataset

DEFAULT_GROUPS = 2000
DEFAULT_SNR_LEVELS = (0., 5., 10., 15., 20.)
TEACHER = "Synthetic linear teacher v1"


def teacher_scores(H: np.ndarray, snr_db: np.ndarray) -> np.ndarray:
    """An explicitly arbitrary learning rule, NOT SINR, rate or a wireless selector."""
    return H.real.mean(axis=2) + .5 * H.imag.mean(axis=2) + .01 * snr_db[:, None] * H.imag[:, :, 0]


def synthetic_demo(config: Config, groups: int = DEFAULT_GROUPS,
                   snr_levels: tuple[float, ...] = DEFAULT_SNR_LEVELS) -> Dataset:
    if type(groups) is not int or groups < 7:
        raise ValueError("Demo için en az 7 bağımsız grup girin.")
    levels = np.asarray(snr_levels, dtype=float)
    if levels.ndim != 1 or not len(levels) or not np.isfinite(levels).all() or len(np.unique(levels)) != len(levels):
        raise ValueError("SNR listesi farklı, sonlu sayılardan oluşmalı.")
    rng = np.random.default_rng(config.seed)
    base = (rng.normal(size=(groups, config.K, config.M)) +
            1j * rng.normal(size=(groups, config.K, config.M))) / np.sqrt(2)
    H = np.repeat(base, len(levels), axis=0)
    snr = np.tile(levels, groups)
    scores = teacher_scores(H, snr)
    users = np.argsort(-scores, axis=1, kind="stable")[:, :config.S]
    mask = np.zeros((len(H), config.K), dtype=np.float32)
    np.put_along_axis(mask, users, 1, axis=1)
    prefix = f"demo-s{config.seed}-m{config.M}-k{config.K}-s{config.S}"
    group_ids = np.array([f"{prefix}-g{i:05d}" for i in range(groups)])
    return Dataset(H, snr, np.array([f"{group}-snr{j}" for group in group_ids for j in range(len(levels))]),
                   np.repeat(group_ids, len(levels)), config, mask,
                   reference_algorithm=np.full(len(H), TEACHER), provenance="synthetic_demo")


def write_demo(config: Config, directory: str | Path, groups: int = DEFAULT_GROUPS,
               snr_levels: tuple[float, ...] = DEFAULT_SNR_LEVELS) -> Dataset:
    data = synthetic_demo(config, groups, snr_levels)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_dataset(data, directory / "synthetic_demo.npz")
    save_dataset(data, directory / "synthetic_demo.csv")
    metadata = dict(provenance=data.provenance, generator_version=1, seed=config.seed,
                    config=config.to_dict(), independent_groups=groups, samples=len(data.H),
                    snr_db=list(snr_levels), reference_algorithm=TEACHER,
                    teacher_rule="mean(real(H), antennas) + 0.5*mean(imag(H), antennas) + 0.01*SNR_dB*imag(H[:,0]); top S",
                    interpretation="Öğrenilebilir sayısal demo; fiziksel kanal, SINR, Sum Rate veya optimum seçim modeli değildir.",
                    reference_sum_rate=None, fingerprint=data.fingerprint())
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return data


def build_demo(config: Config, directory: str | Path = "outputs/demo", groups: int = DEFAULT_GROUPS,
               snr_levels: tuple[float, ...] = DEFAULT_SNR_LEVELS,
               progress: Callable[[str], None] | None = None) -> dict:
    """Create dataset, train, evaluate on held-out groups and export visible artifacts."""
    from src.evaluation import evaluate, export_requests
    from src.plots import render_plots
    from src.training import Predictor, train
    from src.visuals import export_visuals
    directory = Path(directory)
    if progress:
        progress("Öğrenilebilir sentetik demo verisi hazırlanıyor…")
    data = write_demo(config, directory / "data", groups, snr_levels)
    training = train(data, config, directory / "model", progress)
    predictor = Predictor(directory / "model/model.pt")
    report = evaluate(data, predictor, directory / "evaluation")
    render_plots(report, training["history"], directory / "evaluation/plots")
    test = predictor.test_data(data)
    predictions = predictor.predict(test)
    export_requests(test, predictions, directory / "eee")
    export_visuals(test, directory / "visuals", predictions[0], training["history"], report)
    summary = dict(provenance=data.provenance, samples=len(data.H), independent_groups=groups,
                   test_samples=len(test.H), exact_test_accuracy_percent=report["algorithms"][-1]["exact_selection_accuracy_percent"],
                   model=str(directory / "model/model.pt"), data=str(directory / "data/synthetic_demo.npz"),
                   note="Doğruluk yalnız sentetik öğretmen kuralına göredir. Fiziksel Sum Rate hesaplanmamıştır.")
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return summary
