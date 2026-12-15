"""Supervised imitation of EEE PF-SUS labels, preserving MATLAB slot order.

The 100 input columns are used exactly as supplied. No physical rate or
long-term fairness is inferred from binary selection labels.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import random
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import sklearn
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FEATURE_COLUMNS = ([f"Re_H_{i}" for i in range(1, 41)] +
                   [f"Im_H_{i}" for i in range(1, 41)] +
                   [f"Norm_{i}" for i in range(1, 11)] +
                   [f"T_avg_{i}" for i in range(1, 11)])
LABEL_COLUMNS = [f"Label_{i}" for i in range(1, 11)]
TEST_ORDER = (("m1", "test_m1.csv"), ("m07", "test_m07.csv"), ("m2", "test_m2.csv"))


@dataclass(frozen=True)
class PFConfig:
    seed: int = 42
    input_size: int = 100
    K: int = 10
    S: int = 4
    hidden_sizes: tuple[int, ...] = (128, 64)
    dropout: float = .15
    learning_rate: float = .001
    weight_decay: float = .0001
    batch_size: int = 64
    epochs: int = 150
    patience: int = 20
    validation_fraction: float = .2
    cpu_threads: int = 1
    benchmark_warmups: int = 3
    benchmark_repeats: int = 31

    def __post_init__(self) -> None:
        if (self.input_size, self.K, self.S) != (100, 10, 4):
            raise ValueError("PF-SUS sözleşmesi: 100 girdi, 10 kullanıcı, Top-4.")
        for name in ("seed", "batch_size", "epochs", "patience", "cpu_threads", "benchmark_warmups", "benchmark_repeats"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} geçerli bir tam sayı olmalı.")
        if not self.hidden_sizes or any(type(v) is not int or v <= 0 for v in self.hidden_sizes):
            raise ValueError("hidden_sizes pozitif tam sayılardan oluşmalı.")
        if not 0 <= self.dropout < 1 or not 0 < self.validation_fraction < 1:
            raise ValueError("dropout veya validation_fraction geçersiz.")
        if not np.isfinite([self.learning_rate, self.weight_decay]).all() or self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Öğrenme oranı/weight decay geçersiz.")

    @classmethod
    def load(cls, path: str | Path) -> PFConfig:
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        values["hidden_sizes"] = tuple(values.get("hidden_sizes", (128, 64)))
        return cls(**values)


@dataclass
class PFTable:
    X: np.ndarray
    Y: np.ndarray
    path: Path
    sha256: str


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_hashes(values: np.ndarray) -> list[str]:
    return [hashlib.sha256(np.asarray(row, dtype="<f8").tobytes()).hexdigest() for row in values]


def read_pf_csv(path: str | Path, expected_rows: int | None = None) -> PFTable:
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    if header != FEATURE_COLUMNS + LABEL_COLUMNS:
        raise ValueError(f"{path.name}: 110 sütun ve Re_H/Im_H/Norm/T_avg/Label sırası bekleniyor.")
    try:
        values = np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8-sig", ndmin=2)
    except ValueError as exc:
        raise ValueError(f"{path.name}: sayısal veri okunamadı: {exc}") from exc
    if values.shape[1] != 110 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{path.name}: 110 sütunlu, sonlu ve boş olmayan sayısal veri gerekli.")
    if expected_rows is not None and len(values) != expected_rows:
        raise ValueError(f"{path.name}: {expected_rows} satır bekleniyor, {len(values)} bulundu.")
    X, Y = values[:, :100].copy(), values[:, 100:].copy()
    if not np.isin(Y, [0, 1]).all() or not (Y.sum(axis=1) == 4).all():
        raise ValueError(f"{path.name}: her etikette tam 4 adet 1, diğerlerinde 0 olmalı.")
    if (X[:, 80:] < 0).any():
        raise ValueError(f"{path.name}: Norm ve T_avg negatif olamaz.")
    return PFTable(X, Y.astype(np.float32), path.resolve(), file_hash(path))


class PFMLP(nn.Module):
    def __init__(self, config: PFConfig) -> None:
        super().__init__()
        widths = [config.input_size, *config.hidden_sizes, config.K]
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                layers.extend([nn.ReLU(), nn.Dropout(config.dropout)])
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def top4(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities)
    if values.ndim != 2 or values.shape[1] != 10 or not np.isfinite(values).all():
        raise ValueError("Top-4 için [N,10] boyutunda sonlu skorlar gerekli.")
    # Descending score order, with lower user index first on exact ties.
    return np.argsort(-values, axis=1, kind="stable")[:, :4]


def imitation_metrics(selected: np.ndarray, labels: np.ndarray) -> dict:
    if labels.ndim != 2 or labels.shape[1] != 10 or selected.shape != (len(labels), 4):
        raise ValueError("Metrik boyutları geçersiz.")
    if not np.isin(labels, [0, 1]).all() or not (labels.sum(axis=1) == 4).all():
        raise ValueError("Referans maske Top-4 olmalı.")
    if not np.issubdtype(selected.dtype, np.integer) or (selected < 0).any() or (selected >= 10).any():
        raise ValueError("Kullanıcı indeksleri 0..9 aralığında tam sayılar olmalı.")
    if any(len(set(row)) != 4 for row in selected):
        raise ValueError("Her satırda dört farklı kullanıcı olmalı.")
    correct = np.take_along_axis(labels, selected, axis=1).sum(axis=1).astype(int)
    return dict(slots=len(labels), exact_top4_accuracy_percent=float(100 * np.mean(correct == 4)),
                mean_top4_overlap_percent=float(100 * np.mean(correct / 4)),
                mean_correct_users=float(np.mean(correct)),
                overlap_counts={str(i): int(np.sum(correct == i)) for i in range(5)})


def chronological_split(rows: int, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    n_val = max(1, round(rows * fraction))
    if n_val >= rows:
        raise ValueError("Training ve validation için en az birer örnek gerekli.")
    boundary = rows - n_val
    return np.arange(boundary), np.arange(boundary, rows)


def train_pf(table: PFTable, config: PFConfig, directory: str | Path,
             progress: Callable[[str], None] | None = None) -> dict:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(True)
    train_ids, val_ids = chronological_split(len(table.X), config.validation_fraction)
    # No global shuffle: T_avg can contain temporal state. Only training minibatches shuffle.
    train_channels = set(row_hashes(table.X[train_ids, :80]))
    if train_channels & set(row_hashes(table.X[val_ids, :80])):
        raise ValueError("Training/validation sınırında aynı H bulunuyor; grup kimlikleriyle ayrı bir ayrım gerekli.")
    scaler = StandardScaler().fit(table.X[train_ids])
    x = torch.from_numpy(scaler.transform(table.X).astype(np.float32))
    if not torch.isfinite(x).all():
        raise ValueError("Normalizasyon taşması.")
    y = torch.from_numpy(table.Y)
    loader = DataLoader(TensorDataset(x[train_ids], y[train_ids]), batch_size=config.batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(config.seed))
    model = PFMLP(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        total = 0.
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(bx)
        model.eval()
        with torch.inference_mode():
            logits = model(x[val_ids])
            val_loss = criterion(logits, y[val_ids]).item()
            metrics = imitation_metrics(top4(logits.sigmoid().numpy()), table.Y[val_ids])
        entry = dict(epoch=epoch, train_loss=total / len(train_ids), validation_loss=val_loss,
                     validation_exact_top4_accuracy_percent=metrics["exact_top4_accuracy_percent"],
                     validation_overlap_percent=metrics["mean_top4_overlap_percent"])
        if not np.isfinite([entry["train_loss"], val_loss]).all():
            raise ValueError("Eğitim kaybı sonlu değil.")
        history.append(entry)
        if progress:
            progress(f"PF-SUS epoch {epoch}/{config.epochs}: val loss {val_loss:.5f}, tam eşleşme %{metrics['exact_top4_accuracy_percent']:.2f}, örtüşme %{metrics['mean_top4_overlap_percent']:.2f}")
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(config=asdict(config), format_version="pf-sus-v1", feature_columns=FEATURE_COLUMNS,
                    label_columns=LABEL_COLUMNS, source_sha256=table.sha256,
                    train_rows_1based=(train_ids + 1).tolist(), validation_rows_1based=(val_ids + 1).tolist(),
                    best_epoch=best_epoch, best_validation_loss=best_loss, history=history,
                    objective="Supervised imitation of EEE PF-SUS (fairness-aware) reference selections",
                    scaler_fit_rows=len(train_ids),
                    split_note="Chronological first 80% train / final 20% validation by default; only training minibatches shuffle.")
    torch.save(dict(**metadata, state_dict=best_state,
                    scaler_mean=torch.from_numpy(scaler.mean_), scaler_scale=torch.from_numpy(scaler.scale_),
                    scaler_var=torch.from_numpy(scaler.var_)), directory / "model.pt")
    (directory / "training.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    np.savez(directory / "standard_scaler.npz", mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_,
             n_samples_seen=int(scaler.n_samples_seen_), feature_columns=np.array(FEATURE_COLUMNS))
    return metadata


class PFPredictor:
    def __init__(self, checkpoint: str | Path) -> None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload.get("format_version") != "pf-sus-v1" or payload["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError("Bu model PF-SUS 100 girdili veri sözleşmesine ait değil.")
        self.metadata = payload
        self.config = PFConfig(**payload["config"])
        torch.set_num_threads(self.config.cpu_threads)
        self.model = PFMLP(self.config)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.scaler = StandardScaler()
        self.scaler.mean_ = payload["scaler_mean"].numpy()
        self.scaler.scale_ = payload["scaler_scale"].numpy()
        self.scaler.var_ = payload["scaler_var"].numpy()
        self.scaler.n_features_in_ = 100
        self.scaler.n_samples_seen_ = payload["scaler_fit_rows"]

    def transform(self, X: np.ndarray) -> torch.Tensor:
        if X.ndim != 2 or X.shape[1] != 100 or not len(X) or not np.isfinite(X).all():
            raise ValueError("PF-SUS tahmini için sonlu [N,100] girdi gerekli.")
        values = self.scaler.transform(X).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Normalizasyon taşması.")
        return torch.from_numpy(values)

    def predict_proba(self, normalized: torch.Tensor) -> np.ndarray:
        with torch.inference_mode():
            return self.model(normalized).sigmoid().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return top4(self.predict_proba(self.transform(X)))

    def benchmark(self, X: np.ndarray) -> tuple[np.ndarray, dict]:
        # Scaling, file I/O, metrics and training are explicitly outside the timer.
        normalized = self.transform(X)
        for _ in range(self.config.benchmark_warmups):
            top4(self.predict_proba(normalized))
        elapsed = []
        first_users = None
        for _ in range(self.config.benchmark_repeats):
            start = time.perf_counter_ns()
            users = top4(self.predict_proba(normalized))
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
            if first_users is None:
                first_users = users.copy()
            elif not np.array_equal(users, first_users):
                raise ValueError("Tekrarlı inference seçimleri tutarsız.")
        return first_users, dict(ms_per_slot=float(np.median(elapsed) / len(X)),
                                 median_batch_ms=float(np.median(elapsed)), batch_slots=len(X),
                                 p10_batch_ms=float(np.percentile(elapsed, 10)), p90_batch_ms=float(np.percentile(elapsed, 90)),
                                 batch_measurements_ms=elapsed, repeats=self.config.benchmark_repeats,
                                 warmups=self.config.benchmark_warmups,
                                 scope="predict_proba + stable Top-4; full test batch time / slots",
                                 excluded="CSV I/O, StandardScaler transform, training, metrics, physical simulation",
                                 note="Batch-amortized cost; not single-slot online latency.")


def export_indices(path: str | Path, selected: np.ndarray) -> None:
    if selected.ndim != 2 or selected.shape[1] != 4 or not np.issubdtype(selected.dtype, np.integer):
        raise ValueError("Tahminler [N,4] tam sayı matrisi olmalı.")
    if (selected < 0).any() or (selected >= 10).any() or any(len(set(row)) != 4 for row in selected):
        raise ValueError("Her satırda 0..9 aralığında dört farklı kullanıcı indeksi gerekli.")
    np.savetxt(path, selected + 1, fmt="%d", delimiter=",")


def run_pf_pipeline(input_directory: str | Path, output_directory: str | Path,
                     config: PFConfig | None = None, progress: Callable[[str], None] | None = None,
                     expected_train_rows: int = 6000, expected_test_rows: int = 1500) -> dict:
    config = config or PFConfig()
    source, output = Path(input_directory), Path(output_directory)
    inputs = {"train": read_pf_csv(source / "train_PF_SUS.csv", expected_train_rows)}
    for tag, filename in TEST_ORDER:
        inputs[tag] = read_pf_csv(source / filename, expected_test_rows)
    train_channels = set(row_hashes(inputs["train"].X[:, :80]))
    for tag, _ in TEST_ORDER:
        if train_channels & set(row_hashes(inputs[tag].X[:, :80])):
            raise ValueError(f"{tag}: eğitimle aynı H satırları bulundu; bağımsız test olarak kullanılamaz.")
    output.mkdir(parents=True, exist_ok=True)
    copied = output / "inputs"
    handoff = output / "teslim"
    copied.mkdir(exist_ok=True)
    handoff.mkdir(exist_ok=True)
    for table in inputs.values():
        destination = copied / table.path.name
        if destination.exists() and file_hash(destination) != table.sha256:
            raise ValueError("Çıktı klasöründe farklı kaynak verisi var; yeni bir çıktı klasörü seçin.")
        if table.path != destination.resolve():
            shutil.copy2(table.path, destination)
    if progress:
        progress("PF-SUS: kaynaklar doğrulandı. Test satırları korunuyor; training/validation zamansal ayrılıyor.")
    training = train_pf(inputs["train"], config, output / "model", progress)
    predictor = PFPredictor(output / "model/model.pt")
    results = []
    alignment = {}
    # This loop order is part of the MATLAB handoff contract.
    for tag, filename in TEST_ORDER:
        table = inputs[tag]
        selected, timing = predictor.benchmark(table.X)
        metrics = imitation_metrics(selected, table.Y)
        export_path = handoff / f"ml_pred_{tag}.csv"
        export_indices(export_path, selected)
        loaded = np.loadtxt(export_path, delimiter=",", dtype=int, ndmin=2)
        if loaded.shape != (expected_test_rows, 4) or not np.array_equal(loaded, selected + 1):
            raise ValueError("Dışa aktarılan tahminlerin satır/indeks kontrolü başarısız.")
        alignment[tag] = dict(input_file=filename, source_sha256=table.sha256,
                              ordered_feature_row_sha256=row_hashes(table.X),
                              prediction_sha256=file_hash(export_path), index_base=1, has_header=False)
        results.append(dict(test=tag, input_file=filename, prediction_file=export_path.name,
                            **metrics, timing=timing))
        if progress:
            progress(f"{tag}: tam Top-4 %{metrics['exact_top4_accuracy_percent']:.2f}, örtüşme %{metrics['mean_top4_overlap_percent']:.2f}, {timing['ms_per_slot']:.6f} ms/slot (batch)")
    for table in inputs.values():
        if file_hash(table.path) != table.sha256:
            raise ValueError(f"Kaynak dosya işlem sırasında değişmiş: {table.path.name}")
    report = dict(objective="PF-SUS reference imitation (fairness-aware supervised learning)",
                  reference="EEE supplied PF-SUS labels; not Exhaustive Search optimality labels",
                  test_order=[tag for tag, _ in TEST_ORDER], train_rows=len(training["train_rows_1based"]),
                  validation_rows=len(training["validation_rows_1based"]),
                  best_epoch=training["best_epoch"], epochs_run=len(training["history"]),
                  architecture=[100, *config.hidden_sizes, 10], top_k=4, dropout=config.dropout,
                  model_parameters=sum(p.numel() for p in predictor.model.parameters()),
                  feature_columns=FEATURE_COLUMNS, config=asdict(config),
                  metrics_definitions={"exact_top4_accuracy_percent": "100 * mean(predicted user set == reference user set)",
                                       "mean_top4_overlap_percent": "100 * mean(|predicted ∩ reference| / 4)"},
                  tests=results, environment=dict(machine=platform.node(), processor=platform.processor(),
                                                   platform=platform.platform(), python=platform.python_version(),
                                                   torch=str(torch.__version__), sklearn=sklearn.__version__,
                                                   numpy=np.__version__, device="cpu", cpu_threads=torch.get_num_threads()),
                  limitations=["Physical metrics and per-slot optima are evaluated separately by main.py replay.",
                               "T_avg states come from the supplied reference trajectory. Closed-loop ML fairness is not established by selection-label agreement.",
                               "Chronological validation reduces future-to-past mixing. No independent trajectory/group identifiers are supplied.",
                               "Source simulation assumptions were supplied by EEE and are not independently verified from CSV alone."],
                  source_files={key: dict(file=table.path.name, rows=len(table.X), sha256=table.sha256) for key, table in inputs.items()})
    (output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (output / "row_alignment.json").write_text(json.dumps(alignment, indent=2), encoding="utf-8")
    from src.pf_visuals import render_pf_visuals, write_handoff_note
    render_pf_visuals(report, training["history"], handoff)
    write_handoff_note(report, handoff / "MLP_Sonuclar.txt")
    manifest = dict(test_order=report["test_order"], index_base=1, header=False,
                    predictions={r["prediction_file"]: dict(rows=expected_test_rows, columns=4,
                                                          sha256=file_hash(handoff / r["prediction_file"])) for r in results},
                    source_files=report["source_files"], timing_scope=results[0]["timing"]["scope"])
    (handoff / "teslim_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = output / "PF_SUS_MLP_Teslim.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in [*(f"ml_pred_{tag}.csv" for tag, _ in TEST_ORDER), "MLP_Sonuclar.txt",
                     "mlp_mimarisi.png", "egitim_loss.png", "test_top4_sonuclari.png", "teslim_manifest.json"]:
            z.write(handoff / name, name)
    report["handoff_zip"] = str(archive.resolve())
    return report
