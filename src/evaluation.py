from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np

from src.data import Dataset, save_dataset, users_from_text
from src.training import Predictor

ALGORITHMS = ("Random Selection", "Strongest Channel First", "Greedy Selection", "SUS",
              "Exhaustive Search", "MLP User Selection")
RESULT_COLUMNS = ["sample_id", "scenario_hash", "algorithm", "selected_users", "sum_rate",
                  "selection_time_ms", "machine_id"]


def export_requests(data: Dataset, predictions: list[dict], directory: str | Path) -> Path:
    """Freeze exact groups so external EEE calculations can be matched safely."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_dataset(data, directory / "test_channels.csv")
    with (directory / "eee_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for prediction in predictions:
            for algorithm in ALGORITHMS:
                mlp = algorithm == "MLP User Selection"
                writer.writerow(dict(sample_id=prediction["sample_id"],
                                     scenario_hash=prediction["scenario_hash"], algorithm=algorithm,
                                     selected_users=";".join(str(x + 1) for x in prediction["selected_users"]) if mlp else "",
                                     sum_rate="", selection_time_ms=prediction["selection_time_ms"] if mlp else "",
                                     machine_id=prediction["machine_id"] if mlp else ""))
    (directory / "predictions.json").write_text(json.dumps(dict(index_base=0, provenance=data.provenance,
                                                               predictions=predictions), indent=2), encoding="utf-8")
    return directory / "eee_results.csv"


def read_results(path: str | Path, data: Dataset) -> dict[tuple[str, str], dict]:
    by_id = {str(s): i for i, s in enumerate(data.sample_id)}
    results = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if set(RESULT_COLUMNS) - set(reader.fieldnames or []):
            raise ValueError("Sonuç CSV sütunları eksik; dışa aktarılan eee_results.csv şablonunu kullanın.")
        for line, row in enumerate(reader, 2):
            if any(row.get(column) is None for column in RESULT_COLUMNS):
                raise ValueError(f"Sonuç satır {line}: hücreler eksik; boş değerler için CSV ayırıcılarını koruyun.")
            if not any(row.get(k) for k in ("selected_users", "sum_rate", "selection_time_ms")):
                continue
            sid, algorithm = row["sample_id"], row["algorithm"]
            if sid not in by_id or algorithm not in ALGORITHMS:
                raise ValueError(f"Sonuç satır {line}: bilinmeyen test senaryosu veya algoritma.")
            key = (sid, algorithm)
            if key in results:
                raise ValueError(f"Tekrarlanan sonuç: {sid}, {algorithm}.")
            if row["scenario_hash"] != data.scenario_hash(by_id[sid]):
                raise ValueError(f"{sid}: H/SNR/M/K/S değişmiş; eski sonuç kullanılamaz.")
            users = users_from_text(row["selected_users"], data.config)
            result = dict(row, selected_users=users)
            for column in ("sum_rate", "selection_time_ms"):
                value = float(row[column]) if row[column].strip() else None
                if value is not None and (not np.isfinite(value) or value < 0):
                    raise ValueError(f"{sid}: {column} sonlu ve negatif olmayan bir sayı olmalı.")
                result[column] = value
            results[key] = result
    return results


def save_manual_result(path: str | Path, data: Dataset, sample_id: str, algorithm: str,
                       selected_users: str, sum_rate: str, selection_time_ms: str,
                       machine_id: str) -> None:
    """Upsert a result without requiring EEE to edit Python or CSV."""
    if algorithm not in ALGORITHMS or sample_id not in data.sample_id:
        raise ValueError("Geçerli bir test senaryosu ve algoritma seçin.")
    users = users_from_text(selected_users, data.config)
    for name, value in (("Sum Rate", sum_rate), ("Süre", selection_time_ms)):
        if value and (not np.isfinite(float(value)) or float(value) < 0):
            raise ValueError(f"{name} sonlu ve negatif olmayan bir sayı olmalı.")
    path = Path(path)
    rows = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if set(RESULT_COLUMNS) - set(reader.fieldnames or []):
                raise ValueError("Seçilen dosya EEE sonuç dosyası değil.")
            rows = list(reader)
    i = list(data.sample_id).index(sample_id)
    new_row = dict(sample_id=sample_id, scenario_hash=data.scenario_hash(i), algorithm=algorithm,
                   selected_users=";".join(str(x + 1) for x in users), sum_rate=sum_rate,
                   selection_time_ms=selection_time_ms, machine_id=machine_id)
    rows = [row for row in rows if (row["sample_id"], row["algorithm"]) != (sample_id, algorithm)]
    rows.append(new_row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(data: Dataset, predictor: Predictor, output: str | Path,
             results_path: str | Path | None = None,
             evaluator: Callable | None = None) -> dict:
    test = predictor.test_data(data)
    predictions = predictor.predict(test)
    by_prediction = {p["sample_id"]: p for p in predictions}
    results = read_results(results_path, test) if results_path else {}
    for p in predictions:
        key = (p["sample_id"], "MLP User Selection")
        row = results.get(key)
        if row is not None and row["selected_users"] != p["selected_users"]:
            raise ValueError(f"{p['sample_id']}: EEE sonucu mevcut ML seçimiyle uyuşmuyor.")
        rate = row["sum_rate"] if row else None
        if evaluator is not None:
            i = list(test.sample_id).index(p["sample_id"])
            rate = float(evaluator(test.H[i], p["selected_users"], float(test.snr_db[i]), test.config))
            if not np.isfinite(rate) or rate < 0:
                raise ValueError("EEE evaluator sonlu ve negatif olmayan Sum Rate döndürmeli.")
        results[key] = dict(p, sum_rate=rate)
    optimal = {}
    for i, sid in enumerate(test.sample_id):
        # A reference label is not necessarily optimal. Only explicitly supplied
        # exhaustive-search results may be used as the optimality denominator.
        row = results.get((str(sid), "Exhaustive Search"))
        if row and row["sum_rate"] is not None:
            optimal[str(sid)] = row["sum_rate"]
        elif (test.reference_algorithm is not None and
              test.reference_algorithm[i] == "Exhaustive Search" and
              test.reference_sum_rate is not None and np.isfinite(test.reference_sum_rate[i])):
            optimal[str(sid)] = float(test.reference_sum_rate[i])
    summaries = []
    expected = len(test.H)
    local_machine = predictions[0]["machine_id"]
    for algorithm in ALGORITHMS:
        rows = [results.get((str(sid), algorithm)) for sid in test.sample_id]
        rates = [r["sum_rate"] for r in rows if r and r["sum_rate"] is not None]
        times = [r["selection_time_ms"] for r in rows
                 if r and r["selection_time_ms"] is not None and r["machine_id"] == local_machine]
        gaps = []
        for sid, row in zip(test.sample_id, rows):
            if row and row["sum_rate"] is not None and str(sid) in optimal:
                best = optimal[str(sid)]
                if row["sum_rate"] > best + max(1e-8, best * 1e-6):
                    raise ValueError(f"{sid}: {algorithm} Sum Rate, bildirilen Exhaustive Search optimumunu aşıyor.")
                if best > 0:
                    gaps.append(100 * (best - row["sum_rate"]) / best)
        accuracy = None
        if algorithm == "MLP User Selection" and test.selected_mask is not None:
            masks = np.zeros_like(test.selected_mask)
            for i, sid in enumerate(test.sample_id):
                masks[i, by_prediction[str(sid)]["selected_users"]] = 1
            accuracy = float(100 * np.mean(np.all(masks == test.selected_mask, axis=1)))
        summaries.append(dict(algorithm=algorithm, test_samples=expected,
                              rate_samples=len(rates), average_sum_rate=float(np.mean(rates)) if len(rates) == expected else None,
                              average_selection_time_ms=float(np.mean(times)) if len(times) == expected else None,
                              optimality_gap_percent=float(np.mean(gaps)) if len(gaps) == expected else None,
                              exact_selection_accuracy_percent=accuracy,
                              status="tamamlandı" if len(rates) == expected else "Sum Rate verisi bekleniyor"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    by_snr = []
    for level in np.unique(test.snr_db):
        indices = np.flatnonzero(test.snr_db == level)
        bucket = []
        for algorithm in ALGORITHMS:
            rows = [results.get((str(test.sample_id[i]), algorithm)) for i in indices]
            rates = [r["sum_rate"] for r in rows if r and r["sum_rate"] is not None]
            times = [r["selection_time_ms"] for r in rows if r and r["selection_time_ms"] is not None and r["machine_id"] == local_machine]
            gaps = [100 * (optimal[str(test.sample_id[i])] - row["sum_rate"]) / optimal[str(test.sample_id[i])]
                    for i, row in zip(indices, rows) if row and row["sum_rate"] is not None and
                    str(test.sample_id[i]) in optimal and optimal[str(test.sample_id[i])] > 0]
            accuracy = None
            if algorithm == "MLP User Selection" and test.selected_mask is not None:
                correct = [np.array_equal(np.flatnonzero(test.selected_mask[i]), by_prediction[str(test.sample_id[i])]["selected_users"])
                           for i in indices]
                accuracy = float(100 * np.mean(correct))
            bucket.append(dict(algorithm=algorithm, test_samples=len(indices), rate_samples=len(rates),
                               average_sum_rate=float(np.mean(rates)) if len(rates) == len(indices) else None,
                               average_selection_time_ms=float(np.mean(times)) if len(times) == len(indices) else None,
                               optimality_gap_percent=float(np.mean(gaps)) if len(gaps) == len(indices) else None,
                               exact_selection_accuracy_percent=accuracy))
        by_snr.append(dict(snr_db=float(level), algorithms=bucket))
    report = dict(provenance=data.provenance, test_sample_ids=test.sample_id.tolist(), by_snr=by_snr,
                  timing_machine_id=local_machine, algorithms=summaries,
                  note="Süre: CPU, tek örnek; özellik çıkarımı + normalizasyon + inference + top-S. Farklı machine_id süreleri dışlanır.")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return report
