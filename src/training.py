from __future__ import annotations

import json
import platform
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import Config
from src.data import Dataset, group_split, save_dataset
from src.features import features, fit_scaler, normalize
from src.model import MLP


def machine_id() -> str:
    return f"{platform.node()}|{platform.machine()}|cpu|torch={torch.__version__}|threads={torch.get_num_threads()}"


def top_users(scores: np.ndarray, S: int) -> np.ndarray:
    return np.sort(np.argsort(-scores, axis=1, kind="stable")[:, :S], axis=1)


def exact_accuracy(scores: np.ndarray, mask: np.ndarray, S: int) -> float:
    pred = np.zeros_like(mask)
    np.put_along_axis(pred, top_users(scores, S), 1, axis=1)
    return float(np.mean(np.all(pred == mask, axis=1)) * 100)


def train(data: Dataset, config: Config, output: str | Path,
          progress: Callable[[str], None] | None = None) -> dict:
    if data.selected_mask is None:
        raise ValueError("Eğitim için selected_users/selected_mask referans etiketleri gerekli.")
    if (data.config.M, data.config.K, data.config.S) != (config.M, config.K, config.S):
        raise ValueError("Eğitim config ve veri boyutları uyuşmuyor.")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(True)
    split = group_split(data, config.seed)
    x = features(data.H, data.snr_db, config.feature_set)
    mean, std = fit_scaler(x[split["train"]])
    normalized = torch.from_numpy(normalize(x, mean, std))
    labels = torch.from_numpy(data.selected_mask.astype(np.float32))
    train_ids, val_ids = split["train"], split["validation"]
    loader = DataLoader(TensorDataset(normalized[train_ids], labels[train_ids]),
                        batch_size=config.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(config.seed))
    model = MLP(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    history, best_loss, stale = [], float("inf"), 0
    best_state = None
    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)
        model.eval()
        with torch.inference_mode():
            val_logits = model(normalized[val_ids])
            val_loss = criterion(val_logits, labels[val_ids]).item()
            accuracy = exact_accuracy(val_logits.numpy(), data.selected_mask[val_ids], config.S)
        history.append(dict(epoch=epoch + 1, train_loss=total_loss / len(train_ids),
                            validation_loss=val_loss, selection_accuracy=accuracy))
        if not np.isfinite([history[-1]["train_loss"], val_loss]).all():
            raise ValueError("Eğitim kaybı sonlu değil. Veriyi ve learning_rate değerini kontrol edin.")
        if progress:
            progress(f"Epoch {epoch + 1}/{config.epochs} · validation loss {val_loss:.5f} · accuracy %{accuracy:.1f}")
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {name: data.sample_id[ids].tolist() for name, ids in split.items()}
    checkpoint = dict(format_version=1, config=config.to_dict(), state_dict=best_state,
                      mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                      fingerprint=data.fingerprint(), split=manifest, provenance=data.provenance,
                      training_groups=data.group_id[train_ids].tolist(), history=history)
    torch.save(checkpoint, output / "model.pt")
    save_dataset(data, output / "training_data.npz")
    report = dict(history=history, split=manifest, group_counts={
        name: len(np.unique(data.group_id[ids])) for name, ids in split.items()},
        sample_counts={name: len(ids) for name, ids in split.items()},
        provenance=data.provenance, best_validation_loss=best_loss)
    (output / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


class Predictor:
    def __init__(self, checkpoint: str | Path) -> None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Desteklenmeyen checkpoint sürümü.")
        self.config = Config(**payload["config"])
        torch.set_num_threads(self.config.cpu_threads)
        self.model = MLP(self.config)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.mean, self.std = payload["mean"].numpy(), payload["std"].numpy()
        self.metadata = payload

    def predict(self, data: Dataset) -> list[dict]:
        if (data.config.M, data.config.K, data.config.S) != (self.config.M, self.config.K, self.config.S):
            raise ValueError("Model ve veri M/K/S değerleri uyuşmuyor; yeni model eğitin.")
        result = []
        # Warm up before measuring. Each measured sample includes feature extraction,
        # normalization, inference and top-S selection, but not physical rate evaluation.
        with torch.inference_mode():
            self.model(torch.zeros((1, len(self.mean))))
            for i, sample in enumerate(data.sample_id):
                start = time.perf_counter_ns()
                x = normalize(features(data.H[i:i + 1], data.snr_db[i:i + 1], self.config.feature_set), self.mean, self.std)
                logits = self.model(torch.from_numpy(x))
                scores = logits.sigmoid().numpy()
                users = top_users(logits.numpy(), self.config.S)[0]
                elapsed = (time.perf_counter_ns() - start) / 1e6
                result.append(dict(sample_id=str(sample), scenario_hash=data.scenario_hash(i),
                                   selected_users=users.tolist(), scores=scores[0].tolist(),
                                   selection_time_ms=elapsed, machine_id=machine_id()))
        return result

    def test_data(self, data: Dataset) -> Dataset:
        if data.provenance != self.metadata["provenance"]:
            raise ValueError("Model ve değerlendirme verisinin kaynakları (provenance) uyuşmuyor.")
        if data.fingerprint() != self.metadata["fingerprint"]:
            raise ValueError("Değerlendirme için eğitimde kullanılan veri dosyasını yükleyin; kayıtlı test ayrımı kullanılacak.")
        ids = self.metadata["split"]["test"]
        by_id = {str(s): i for i, s in enumerate(data.sample_id)}
        return data.subset([by_id[s] for s in ids])
