from __future__ import annotations

import numpy as np


def features(H: np.ndarray, snr_db: np.ndarray, feature_set: str = "raw") -> np.ndarray:
    """Only channel real/imaginary components and SNR; no labels or rate leakage."""
    values = np.concatenate([H.real.reshape(len(H), -1), H.imag.reshape(len(H), -1),
                             np.asarray(snr_db).reshape(-1, 1)], axis=1)
    if feature_set == "channel":
        power = np.sum(np.abs(H) ** 2, axis=2)
        gram = H @ H.conj().swapaxes(-1, -2)
        denominator = np.sqrt(power[:, :, None] * power[:, None, :])
        correlation = np.divide(np.abs(gram), denominator, out=np.zeros_like(denominator), where=denominator > 0)
        a, b = np.triu_indices(H.shape[1], k=1)
        values = np.concatenate([values, power, np.clip(correlation[:, a, b], 0, 1)], axis=1)
    elif feature_set != "raw":
        raise ValueError("Bilinmeyen özellik kümesi.")
    if not np.isfinite(values).all():
        raise ValueError("Özellikler sonlu olmalı.")
    return values.astype(np.float64)


def fit_scaler(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std < 1e-8] = 1
    return mean, std


def normalize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    result = ((values - mean) / std).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Normalizasyon taşması: veri ölçeğini kontrol edin.")
    return result
