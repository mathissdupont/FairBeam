from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import Config


def provenance_label(value: str) -> str:
    return {"eee": "EEE verisi", "software_fixture": "YAZILIM TESTİ · fiziksel deney değil",
            "synthetic_demo": "SENTETİK DEMO · fiziksel deney değil",
            "synthetic_simulation": "SENTETİK SİMÜLASYON · Rayleigh / ZF"}.get(value, value)


def integer(value: object, name: str) -> int:
    """Reject fractional values instead of silently truncating user input."""
    number = float(value)
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name}: tam sayı bekleniyor ({value!r}).")
    return int(number)


def users_from_text(value: str, config: Config) -> list[int]:
    users = [integer(x.strip(), "Kullanıcı") for x in value.replace(";", ",").split(",") if x.strip()]
    if len(users) != config.S or len(set(users)) != config.S:
        raise ValueError(f"Tam {config.S} farklı kullanıcı girin; örnek: 1, 3, 6.")
    if any(x < 1 or x > config.K for x in users):
        raise ValueError(f"Kullanıcı numaraları 1–{config.K} arasında olmalı.")
    return sorted(x - 1 for x in users)


@dataclass
class Dataset:
    H: np.ndarray
    snr_db: np.ndarray
    sample_id: np.ndarray
    group_id: np.ndarray
    config: Config
    selected_mask: np.ndarray | None = None
    reference_sum_rate: np.ndarray | None = None
    reference_algorithm: np.ndarray | None = None
    provenance: str = "eee"

    def __post_init__(self) -> None:
        self.H = np.asarray(self.H, dtype=np.complex128)
        n = len(self.H)
        if n == 0 or self.H.shape != (n, self.config.K, self.config.M):
            raise ValueError(f"H boyutu [N, {self.config.K}, {self.config.M}], N > 0 olmalı.")
        if not np.isfinite(self.H).all():
            raise ValueError("H eksik, NaN veya sonsuz değer içeriyor.")
        self.snr_db = np.asarray(self.snr_db, dtype=float)
        if self.snr_db.shape != (n,) or not np.isfinite(self.snr_db).all():
            raise ValueError("Her örnek için sonlu bir snr_db gerekli.")
        for field in ("sample_id", "group_id"):
            raw = np.asarray(getattr(self, field))
            if raw.dtype.kind not in {"U", "S"}:
                raise ValueError(f"{field} metinlerden oluşmalı; eksik/None değer kullanılamaz.")
            values = raw.astype(str)
            if values.shape != (n,) or any(not s.strip() for s in values):
                raise ValueError(f"Her örnek için boş olmayan {field} gerekli.")
            setattr(self, field, values)
        if len(set(self.sample_id)) != n:
            raise ValueError("sample_id benzersiz olmalı; türev senaryolarda aynı group_id kullanın.")
        channel_groups: dict[str, str] = {}
        for H, group in zip(self.H, self.group_id):
            digest = hashlib.sha256(np.asarray(H, dtype="<c16").tobytes()).hexdigest()
            if digest in channel_groups and channel_groups[digest] != group:
                raise ValueError("Aynı H matrisi farklı group_id değerleriyle verilmiş; veri sızıntısını önlemek için aynı grubu kullanın.")
            channel_groups[digest] = group
        if self.selected_mask is not None:
            mask = np.asarray(self.selected_mask)
            if mask.shape != (n, self.config.K) or not np.isin(mask, [0, 1]).all():
                raise ValueError("selected_mask [N, K] boyutunda ikili vektör olmalı.")
            if not (mask.sum(axis=1) == self.config.S).all():
                raise ValueError("Her selected_mask tam S adet 1 içermeli.")
            self.selected_mask = mask.astype(np.float32)
        if self.reference_sum_rate is not None:
            rates = np.asarray(self.reference_sum_rate, dtype=float)
            if rates.shape != (n,) or np.isinf(rates).any() or (rates < 0).any():
                raise ValueError("reference_sum_rate negatif olamaz; eksik değer NaN olmalı.")
            if self.selected_mask is None and np.isfinite(rates).any():
                raise ValueError("Referans Sum Rate için referans kullanıcı seçimi gerekli.")
            self.reference_sum_rate = rates
        if self.reference_algorithm is not None:
            self.reference_algorithm = np.asarray(self.reference_algorithm).astype(str)
            if self.reference_algorithm.shape != (n,):
                raise ValueError("reference_algorithm [N] boyutunda olmalı.")
        if self.provenance not in {"eee", "software_fixture", "synthetic_demo", "synthetic_simulation"}:
            raise ValueError("Geçersiz veri kaynağı (provenance).")

    def subset(self, indices: np.ndarray | list[int]) -> Dataset:
        optional = {key: None if getattr(self, key) is None else getattr(self, key)[indices]
                    for key in ("selected_mask", "reference_sum_rate", "reference_algorithm")}
        return Dataset(self.H[indices], self.snr_db[indices], self.sample_id[indices],
                       self.group_id[indices], self.config, **optional, provenance=self.provenance)

    def scenario_hash(self, i: int) -> str:
        h = hashlib.sha256()
        h.update(np.asarray(self.H[i].real, dtype="<f8").tobytes())
        h.update(np.asarray(self.H[i].imag, dtype="<f8").tobytes())
        h.update(np.asarray([self.snr_db[i]], dtype="<f8").tobytes())
        h.update(json.dumps([self.config.M, self.config.K, self.config.S]).encode())
        return h.hexdigest()

    def fingerprint(self) -> str:
        records = [(str(s), str(g), self.scenario_hash(i),
                    None if self.selected_mask is None else self.selected_mask[i].tolist())
                   for i, (s, g) in enumerate(zip(self.sample_id, self.group_id))]
        return hashlib.sha256(json.dumps(sorted(records), sort_keys=True).encode()).hexdigest()


def csv_columns(config: Config) -> list[str]:
    return ["sample_id", "group_id", "M", "K", "S", "snr_db", "selected_users",
            "reference_sum_rate", "reference_algorithm", "provenance"] + [
        f"h_{part}_u{u + 1}_a{a + 1}" for part in ("re", "im")
        for u in range(config.K) for a in range(config.M)]


def write_csv_template(path: str | Path, config: Config) -> None:
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=csv_columns(config)).writeheader()


def save_dataset(data: Dataset, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npz":
        payload = {key: getattr(data, key) for key in ("H", "snr_db", "sample_id", "group_id")}
        payload.update({key: getattr(data, key) for key in
                        ("selected_mask", "reference_sum_rate", "reference_algorithm")
                        if getattr(data, key) is not None})
        if data.selected_mask is not None:
            payload["selected_users"] = np.array([np.flatnonzero(m) for m in data.selected_mask])
        np.savez_compressed(path, **payload, M=data.config.M, K=data.config.K,
                            S=data.config.S, provenance=data.provenance)
        return
    if path.suffix.lower() != ".csv":
        raise ValueError("Dosya uzantısı .csv veya .npz olmalı.")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns(data.config))
        writer.writeheader()
        for i in range(len(data.H)):
            row = dict(sample_id=data.sample_id[i], group_id=data.group_id[i],
                       M=data.config.M, K=data.config.K, S=data.config.S,
                       snr_db=data.snr_db[i], selected_users="", reference_sum_rate="",
                       reference_algorithm="", provenance=data.provenance)
            if data.selected_mask is not None:
                row["selected_users"] = ";".join(str(x + 1) for x in np.flatnonzero(data.selected_mask[i]))
            if data.reference_sum_rate is not None and np.isfinite(data.reference_sum_rate[i]):
                row["reference_sum_rate"] = data.reference_sum_rate[i]
            if data.reference_algorithm is not None:
                row["reference_algorithm"] = data.reference_algorithm[i]
            for part, matrix in (("re", data.H[i].real), ("im", data.H[i].imag)):
                row.update({f"h_{part}_u{u + 1}_a{a + 1}": matrix[u, a]
                            for u in range(data.config.K) for a in range(data.config.M)})
            writer.writerow(row)


def _check_config(values: dict, config: Config) -> None:
    for key in ("M", "K", "S"):
        if integer(values[key], key) != getattr(config, key):
            raise ValueError(f"Dosyadaki {key} ile panel/config uyuşmuyor.")


def load_dataset(path: str | Path, config: Config) -> Dataset:
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as f:
            required = {"H", "snr_db", "sample_id", "group_id", "M", "K", "S"}
            if required - set(f.files):
                raise ValueError(f"Eksik NPZ alanları: {sorted(required - set(f.files))}")
            _check_config({k: f[k].item() for k in ("M", "K", "S")}, config)
            mask = f["selected_mask"] if "selected_mask" in f else None
            if "selected_users" in f:
                users = np.asarray(f["selected_users"])
                if users.shape != (len(f["H"]), config.S):
                    raise ValueError("NPZ selected_users [N, S] olmalı (0 tabanlı).")
                masks = np.zeros((len(f["H"]), config.K))
                for i, row in enumerate(users):
                    ids = [integer(x, "selected_users") for x in row]
                    if len(set(ids)) != config.S or any(x < 0 or x >= config.K for x in ids):
                        raise ValueError("NPZ selected_users 0..K-1 aralığında S farklı indeks olmalı.")
                    masks[i, ids] = 1
                if mask is not None and not np.array_equal(masks, mask):
                    raise ValueError("selected_users ile selected_mask uyuşmuyor.")
                mask = masks.astype(np.float32)
            data = Dataset(*(f[k] for k in ("H", "snr_db", "sample_id", "group_id")), config,
                           selected_mask=mask,
                           **{k: f[k] if k in f else None for k in
                              ("reference_sum_rate", "reference_algorithm")},
                           provenance=str(f["provenance"].item()) if "provenance" in f else "eee")
            return data
    if path.suffix.lower() != ".csv":
        raise ValueError("CSV veya NPZ yükleyin.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = set(csv_columns(config)) - {"selected_users", "reference_sum_rate",
                                               "reference_algorithm", "provenance"}
        if required - set(reader.fieldnames or []):
            raise ValueError(f"Eksik CSV sütunları: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV boş. Şablona en az bir senaryo ekleyin.")
    hs, masks, rates, algorithms = [], [], [], []
    labeled = [bool((r.get("selected_users") or "").strip()) for r in rows]
    if any(labeled) and not all(labeled):
        raise ValueError("Referans seçimi tüm satırlarda dolu veya tümünde boş olmalı.")
    provenance = {r.get("provenance") or "eee" for r in rows}
    if len(provenance) != 1:
        raise ValueError("Fixture ve gerçek veriler aynı dosyada birleştirilemez.")
    for line, row in enumerate(rows, 2):
        try:
            _check_config(row, config)
            parts = [np.array([float(row[f"h_{p}_u{u + 1}_a{a + 1}"])
                               for u in range(config.K) for a in range(config.M)])
                     .reshape(config.K, config.M) for p in ("re", "im")]
            hs.append(parts[0] + 1j * parts[1])
            if all(labeled):
                mask = np.zeros(config.K)
                mask[users_from_text(row["selected_users"], config)] = 1
                masks.append(mask)
            rates.append(float(row["reference_sum_rate"]) if row.get("reference_sum_rate") else np.nan)
            algorithms.append(row.get("reference_algorithm") or "unspecified")
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"CSV satır {line}: {exc}") from exc
    return Dataset(np.array(hs), np.array([float(r["snr_db"]) for r in rows]),
                   np.array([r["sample_id"] for r in rows]), np.array([r["group_id"] for r in rows]),
                   config, np.array(masks) if all(labeled) else None,
                   np.array(rates), np.array(algorithms), provenance.pop())


def group_split(data: Dataset, seed: int) -> dict[str, np.ndarray]:
    groups = np.unique(data.group_id)
    if len(groups) < 7:
        raise ValueError("70/15/15 ayrımı için en az 7 bağımsız group_id gerekli; daha fazla veri önerilir.")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_train = min(len(groups) - 2, max(1, round(len(groups) * .70)))
    n_val = min(len(groups) - n_train - 1, max(1, round(len(groups) * .15)))
    boundaries = (n_train, n_train + n_val)
    parts = np.split(groups, boundaries)
    return {name: np.flatnonzero(np.isin(data.group_id, values))
            for name, values in zip(("train", "validation", "test"), parts)}


def software_fixture(config: Config, groups: int = 30) -> Dataset:
    """Arbitrary numerical test inputs/labels. NOT a wireless simulation."""
    rng = np.random.default_rng(config.seed)
    n = groups * 2
    base = rng.normal(size=(groups, config.K, config.M)) + 1j * rng.normal(size=(groups, config.K, config.M))
    H = np.repeat(base, 2, axis=0)
    masks = np.zeros((n, config.K))
    for group in range(groups):
        masks[2 * group:2 * group + 2, rng.choice(config.K, config.S, replace=False)] = 1
    return Dataset(H, np.tile([config.snr_db, config.snr_db + 2], groups),
                   np.array([f"fixture-{i}" for i in range(n)]),
                   np.array([f"fixture-group-{i // 2}" for i in range(n)]),
                   config, masks, provenance="software_fixture")
