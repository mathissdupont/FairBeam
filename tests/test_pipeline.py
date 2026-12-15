from __future__ import annotations

import csv
from dataclasses import replace

import numpy as np
import pytest

from src.config import Config
from src.data import Dataset, group_split, load_dataset, save_dataset, software_fixture, users_from_text
from src.evaluation import ALGORITHMS, evaluate, export_requests, read_results, save_manual_result
from src.features import features, fit_scaler
from src.integration import evaluate_sum_rate
from src.training import Predictor, top_users, train


@pytest.fixture
def config() -> Config:
    return Config(epochs=4, patience=2, batch_size=16)


@pytest.fixture
def data(config: Config) -> Dataset:
    return software_fixture(config, groups=20)


@pytest.fixture
def predictor(tmp_path, data, config) -> Predictor:
    train(data, config, tmp_path / "model")
    return Predictor(tmp_path / "model/model.pt")


@pytest.mark.parametrize("suffix", [".csv", ".npz"])
def test_roundtrip(tmp_path, data, suffix):
    path = tmp_path / ("data" + suffix)
    save_dataset(data, path)
    loaded = load_dataset(path, data.config)
    np.testing.assert_array_equal(loaded.H, data.H)
    np.testing.assert_array_equal(loaded.selected_mask, data.selected_mask)
    assert loaded.fingerprint() == data.fingerprint()
    assert loaded.provenance == "software_fixture"


@pytest.mark.parametrize("suffix", [".csv", ".npz"])
def test_unlabeled_prediction_data_roundtrip(tmp_path, data, suffix):
    data.selected_mask = None
    path = tmp_path / ("unlabeled" + suffix)
    save_dataset(data, path)
    assert load_dataset(path, data.config).selected_mask is None


def test_npz_users_only_and_rates(tmp_path, data):
    path = tmp_path / "external.npz"
    np.savez(path, H=data.H, sample_id=data.sample_id, group_id=data.group_id,
             snr_db=data.snr_db, M=4, K=8, S=3,
             selected_users=np.array([np.flatnonzero(m) for m in data.selected_mask]),
             reference_sum_rate=np.ones(len(data.H)))
    loaded = load_dataset(path, data.config)
    np.testing.assert_array_equal(loaded.selected_mask, data.selected_mask)


def test_reject_inconsistent_npz_labels(tmp_path, data):
    path = tmp_path / "external.npz"
    save_dataset(data, path)
    with np.load(path, allow_pickle=False) as f:
        values = dict(f)
    values["selected_users"] = np.tile([0, 1, 2], (len(data.H), 1))
    np.savez(path, **values)
    with pytest.raises(ValueError, match="uyuşmuyor"):
        load_dataset(path, data.config)


@pytest.mark.parametrize("change", ["shape", "nan", "mask", "duplicate_id", "missing_group", "channel_group"])
def test_bad_dataset_rejected(data, change):
    if change == "shape":
        data.H = data.H[:, :, :2]
    elif change == "nan":
        data.H[0, 0, 0] = np.nan
    elif change == "mask":
        data.selected_mask[0] = 0
    elif change == "duplicate_id":
        data.sample_id[1] = data.sample_id[0]
    elif change == "missing_group":
        data.group_id[0] = ""
    elif change == "channel_group":
        data.group_id[1] = "other"
    with pytest.raises(ValueError):
        data.__post_init__()


@pytest.mark.parametrize("value", ["1,1,3", "0,2,3", "1,2,9", "1.2,2,3", "1,2"])
def test_invalid_user_lists(config, value):
    with pytest.raises(ValueError):
        users_from_text(value, config)


def test_group_split_and_train_only_scaling(data, predictor):
    split = group_split(data, data.config.seed)
    groups = [set(data.group_id[v]) for v in split.values()]
    assert all(not a & b for i, a in enumerate(groups) for b in groups[i + 1:])
    assert sum(len(v) for v in split.values()) == len(data.H)
    assert [len(g) for g in groups] == [14, 3, 3]
    mean, std = fit_scaler(features(data.H, data.snr_db)[split["train"]])
    np.testing.assert_array_equal(predictor.mean, mean)
    np.testing.assert_array_equal(predictor.std, std)


def test_training_data_snapshot(tmp_path, data, config):
    train(data, config, tmp_path)
    reloaded = load_dataset(tmp_path / "training_data.npz", config)
    assert reloaded.fingerprint() == data.fingerprint()


def test_short_result_row_has_clear_error(tmp_path, data):
    from src.evaluation import RESULT_COLUMNS
    path = tmp_path / "short.csv"
    path.write_text(",".join(RESULT_COLUMNS) + "\nfixture-1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hücreler eksik"):
        read_results(path, data)


def test_reproducible_training(tmp_path, data, config, predictor):
    train(data, config, tmp_path / "second")
    second = Predictor(tmp_path / "second/model.pt")
    np.testing.assert_array_equal([p["scores"] for p in predictor.predict(data)],
                                  [p["scores"] for p in second.predict(data)])


def test_predict_exactly_s_and_stable_ties(data, predictor):
    for result in predictor.predict(data):
        assert len(set(result["selected_users"])) == data.config.S
        assert len(result["scores"]) == data.config.K
        assert result["selection_time_ms"] > 0
    np.testing.assert_array_equal(top_users(np.zeros((1, 8)), 3), [[0, 1, 2]])


def test_missing_evaluator_and_rates_stay_pending(tmp_path, data, predictor):
    with pytest.raises(NotImplementedError, match="bağlı değil"):
        evaluate_sum_rate(data.H[0], [0, 1, 2], 10, data.config)
    report = evaluate(data, predictor, tmp_path / "evaluation")
    assert all(r["average_sum_rate"] is None for r in report["algorithms"])
    assert all(r["optimality_gap_percent"] is None for r in report["algorithms"])
    assert report["algorithms"][-1]["exact_selection_accuracy_percent"] is not None


def filled_results(tmp_path, data, predictor):
    test = predictor.test_data(data)
    predictions = predictor.predict(test)
    path = export_requests(test, predictions, tmp_path / "eee")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["selected_users"] = row["selected_users"] or "1;2;3"
        row["sum_rate"] = "10" if row["algorithm"] == "Exhaustive Search" else "8"
        row["selection_time_ms"] = row["selection_time_ms"] or "2"
        row["machine_id"] = predictions[0]["machine_id"]
    return test, path, rows


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_full_comparison_and_partial_coverage(tmp_path, data, predictor):
    test, path, rows = filled_results(tmp_path, data, predictor)
    write_rows(path, rows)
    report = evaluate(data, predictor, tmp_path / "metrics", path)
    assert all(r["rate_samples"] == len(test.H) for r in report["algorithms"])
    assert report["algorithms"][-1]["optimality_gap_percent"] == pytest.approx(20)
    rows[0]["sum_rate"] = ""
    write_rows(path, rows)
    report = evaluate(data, predictor, tmp_path / "partial", path)
    assert report["algorithms"][0]["average_sum_rate"] is None


def test_foreign_machine_times_excluded(tmp_path, data, predictor):
    _, path, rows = filled_results(tmp_path, data, predictor)
    for row in rows:
        if row["algorithm"] != "MLP User Selection":
            row["machine_id"] = "different-machine"
    write_rows(path, rows)
    report = evaluate(data, predictor, tmp_path / "metrics", path)
    assert all(r["average_selection_time_ms"] is None for r in report["algorithms"][:-1])
    assert report["algorithms"][-1]["average_selection_time_ms"] is not None


@pytest.mark.parametrize("fault", ["hash", "users", "duplicate", "negative", "bad_optimum"])
def test_external_results_validation(tmp_path, data, predictor, fault):
    _, path, rows = filled_results(tmp_path, data, predictor)
    if fault == "hash":
        rows[0]["scenario_hash"] = "stale"
    elif fault == "users":
        mlp = next(row for row in rows if row["algorithm"] == "MLP User Selection")
        chosen = users_from_text(mlp["selected_users"], data.config)
        alternative = next(u for u in range(data.config.K) if u not in chosen)
        mlp["selected_users"] = ";".join(str(u + 1) for u in sorted([alternative, *chosen[1:]]))
    elif fault == "duplicate":
        rows.append(dict(rows[0]))
    elif fault == "negative":
        rows[0]["sum_rate"] = "-1"
    else:
        rows[0]["sum_rate"] = "11"
    write_rows(path, rows)
    with pytest.raises(ValueError):
        evaluate(data, predictor, tmp_path / "metrics", path)


def test_evaluation_requires_original_split(data, predictor):
    data.H[0, 0, 0] += 1
    with pytest.raises(ValueError, match="eğitimde"):
        predictor.test_data(data)


def test_manual_result_upsert(tmp_path, data, predictor):
    test = predictor.test_data(data)
    path = tmp_path / "manual.csv"
    sample = str(test.sample_id[0])
    for rate in ("5", "6"):
        save_manual_result(path, test, sample, "SUS", "1,3,6", rate, "", "")
    rows = read_results(path, test)
    assert len(rows) == 1
    assert rows[sample, "SUS"]["sum_rate"] == 6


def test_gui_entry_and_result_form(tmp_path, config, data, predictor, monkeypatch):
    import tkinter as tk
    from src.gui import App
    from tkinter import messagebox
    root = tk.Tk()
    root.withdraw()
    try:
        app = App(root, config)
        app.sample.set("manual-1")
        app.group.set("base-1")
        app.users.set("1,3,6")
        for u, row in enumerate(app.matrix):
            for j, var in enumerate(row):
                var.set(str(u * 8 + j + .5))
        app.add_sample()
        assert app.data.H.shape == (1, 8, 4)
        assert app.data.selected_mask[0, [0, 2, 5]].sum() == 3
        assert len(app.tree.get_children()) == 1
        app.data = data
        app.refresh()
        model_dir = tmp_path / "gui_model"
        train(data, config, model_dir)
        app.model_path.set(str(model_dir / "model.pt"))
        app._prepare_test()
        assert str(app.result_users_entry.cget("state")) == "readonly"
        app.result_path.set(str(tmp_path / "gui_results.csv"))
        app.result_rate.set("7.5")
        app.save_result()
        rows = read_results(app.result_path.get(), app.test)
        assert rows[app.result_sample.get(), "MLP User Selection"]["sum_rate"] == 7.5
        app.result_algorithm.set("SUS")
        app.fill_result_selection()
        assert app.result_users.get() == ""
        assert app.result_rate.get() == ""
        assert str(app.result_users_entry.cget("state")) == "normal"
    finally:
        root.destroy()
