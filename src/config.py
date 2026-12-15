from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    M: int = 4
    K: int = 8
    S: int = 3
    snr_db: float = 10.0
    seed: int = 42
    hidden_sizes: tuple[int, ...] = (64, 32)
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    patience: int = 12
    cpu_threads: int = 1
    feature_set: str = "raw"

    def __post_init__(self) -> None:
        for name in ("M", "K", "S", "seed", "epochs", "batch_size", "patience", "cpu_threads"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name}: geçerli bir tam sayı girin.")
        if self.S > min(self.K, self.M):
            raise ValueError("S, K ve M değerlerinden büyük olamaz (başlangıç ZF sistemi).")
        if not math.isfinite(self.snr_db):
            raise ValueError("SNR sonlu bir sayı olmalı.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate pozitif ve sonlu olmalı.")
        if not self.hidden_sizes or any(type(n) is not int or n < 1 for n in self.hidden_sizes):
            raise ValueError("hidden_sizes pozitif tam sayılardan oluşmalı.")
        if self.feature_set not in {"raw", "channel"}:
            raise ValueError("feature_set raw veya channel olmalı.")

    @property
    def input_size(self) -> int:
        extra = self.K + self.K * (self.K - 1) // 2 if self.feature_set == "channel" else 0
        return 2 * self.K * self.M + 1 + extra

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> Config:
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Bilinmeyen config alanları: {sorted(unknown)}")
        if "hidden_sizes" in values:
            values["hidden_sizes"] = tuple(values["hidden_sizes"])
        return cls(**values)
