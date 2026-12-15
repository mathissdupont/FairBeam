from __future__ import annotations

from typing import Protocol

import numpy as np

from src.config import Config


class SumRateEvaluator(Protocol):
    def __call__(self, H: np.ndarray, selected_users: list[int], snr_db: float,
                 config: Config) -> float: ...


def evaluate_sum_rate(H: np.ndarray, selected_users: list[int], snr_db: float,
                      config: Config) -> float:
    """EEE integration point. Python indices are 0-based; UI/CSV are 1-based."""
    raise NotImplementedError(
        "EEE fiziksel Sum Rate hesaplayıcısı bağlı değil. Seçim isteklerini dışa aktarın; "
        "EEE sonuçlarını CSV veya panel üzerinden girin."
    )
