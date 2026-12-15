from __future__ import annotations

import csv
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from src.pf_sus import (FEATURE_COLUMNS, LABEL_COLUMNS, TEST_ORDER, PFConfig, PFPredictor,
                        chronological_split, export_indices, file_hash, imitation_metrics,
                        read_pf_csv, run_pf_pipeline, top4, train_pf)


def write_source(path: Path, rows: int, seed: int = 1) -> np.ndarray:
    """Numerical fixture only; not EEE physical results."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, 100))
    X[:, 80:] = np.abs(X[:, 80:])
    X[-max(1, rows // 5):, :3] += 5  # Train-only normalization must not absorb validation shift.
    Y = np.zeros((rows, 10))
    np.put_along_axis(Y, np.argsort(-X[:, :10], axis=1)[:, :4], 1, axis=1)
    values = np.concatenate([X, Y], axis=1)
    np.savetxt(path, values, delimiter=",", header=",".join(FEATURE_COLUMNS + LABEL_COLUMNS), comments="")
    return values


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.csv"
    values = write_source(path, 50)
    return path, values


def test_reader_preserves_feature_label_and_slot_order(source):
    path, values = source
    table = read_pf_csv(path, 50)
    np.testing.assert_array_equal(table.X, values[:, :100])
    np.testing.assert_array_equal(table.Y, values[:, 100:])


@pytest.mark.parametrize("fault", ["header", "label_count", "label_fraction", "nan", "negative_history", "row_count"])
def test_reader_rejects_bad_contract(source, fault):
    path, values = source
    if fault == "row_count":
        with pytest.raises(ValueError, match="satır"):
            read_pf_csv(path, 1500)
        return
    if fault == "header":
        header = FEATURE_COLUMNS + LABEL_COLUMNS
        header[0], header[1] = header[1], header[0]
    else:
        header = FEATURE_COLUMNS + LABEL_COLUMNS
        if fault == "label_count":
            values[0, 100:] = 0
        elif fault == "label_fraction":
            values[0, 100] = .5
        elif fault == "nan":
            values[0, 0] = np.nan
        else:
            values[0, 90] = -1
    np.savetxt(path, values, delimiter=",", header=",".join(header), comments="")
    with pytest.raises(ValueError):
        read_pf_csv(path, 50)


def test_top4_has_exactly_four_and_stable_ties():
    scores = np.array([[.9, .5, .5, .5, .5, .3, .2, .1, 0, 0]])
    np.testing.assert_array_equal(top4(scores), [[0, 1, 2, 3]])
    np.testing.assert_array_equal(top4(np.zeros((2, 10))), np.tile([0, 1, 2, 3], (2, 1)))


def test_exact_accuracy_and_overlap_are_distinct():
    labels = np.tile([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], (3, 1))
    selected = np.array([[3, 2, 1, 0], [0, 1, 4, 5], [4, 5, 6, 7]])
    metrics = imitation_metrics(selected, labels)
    assert metrics["exact_top4_accuracy_percent"] == pytest.approx(100 / 3)
    assert metrics["mean_top4_overlap_percent"] == 50
    assert metrics["mean_correct_users"] == 2
    with pytest.raises(ValueError):
        imitation_metrics(np.array([[0, 0, 1, 2]] * 3), labels)


def test_scaler_fits_only_training_and_checkpoint_reloads(tmp_path, source):
    path, values = source
    table = read_pf_csv(path)
    config = PFConfig(epochs=2, patience=1, benchmark_warmups=1, benchmark_repeats=2)
    train_pf(table, config, tmp_path / "model")
    predictor = PFPredictor(tmp_path / "model/model.pt")
    train_ids, validation_ids = chronological_split(50, .2)
    assert np.array_equal(train_ids, np.arange(40))
    assert np.array_equal(validation_ids, np.arange(40, 50))
    expected = StandardScaler().fit(values[:40, :100])
    np.testing.assert_array_equal(predictor.scaler.mean_, expected.mean_)
    np.testing.assert_array_equal(predictor.scaler.scale_, expected.scale_)
    assert not np.allclose(predictor.scaler.mean_, values[:, :100].mean(axis=0))
    direct = predictor.predict(table.X)
    # A permuted input may be supplied, but each returned row still corresponds to that input row.
    permutation = np.arange(49, -1, -1)
    np.testing.assert_array_equal(predictor.predict(table.X[permutation]), direct[permutation])
    selected, timing = predictor.benchmark(table.X)
    np.testing.assert_array_equal(selected, direct)
    assert timing["ms_per_slot"] == timing["median_batch_ms"] / 50
    assert timing["repeats"] == 2


def test_export_is_headerless_one_based_and_preserves_rows(tmp_path):
    selected = np.array([[9, 0, 3, 5], [2, 8, 6, 1]])
    path = tmp_path / "ml_pred.csv"
    export_indices(path, selected)
    assert path.read_text().splitlines() == ["10,1,4,6", "3,9,7,2"]
    assert np.loadtxt(path, delimiter=",").shape == (2, 4)


def test_pipeline_keeps_order_and_packages_only_handoff(tmp_path):
    source_dir = tmp_path / "inputs"
    source_dir.mkdir()
    write_source(source_dir / "train_PF_SUS.csv", 30, seed=1)
    for i, (_, filename) in enumerate(TEST_ORDER, 2):
        write_source(source_dir / filename, 12, seed=i)
    before = {p.name: file_hash(p) for p in source_dir.glob("*.csv")}
    config = PFConfig(epochs=2, patience=1, benchmark_warmups=1, benchmark_repeats=2)
    output = tmp_path / "output"
    report = run_pf_pipeline(source_dir, output, config, expected_train_rows=30, expected_test_rows=12)
    assert report["test_order"] == ["m1", "m07", "m2"]
    predictor = PFPredictor(output / "model/model.pt")
    for tag, filename in TEST_ORDER:
        data = read_pf_csv(source_dir / filename)
        expected = predictor.predict(data.X) + 1
        actual = np.loadtxt(output / f"teslim/ml_pred_{tag}.csv", delimiter=",", dtype=int)
        np.testing.assert_array_equal(actual, expected)
    assert before == {p.name: file_hash(p) for p in source_dir.glob("*.csv")}
    with zipfile.ZipFile(output / "PF_SUS_MLP_Teslim.zip") as archive:
        assert [name for name in archive.namelist() if name.endswith(".csv")] == ["ml_pred_m1.csv", "ml_pred_m07.csv", "ml_pred_m2.csv"]
        assert not any(name.endswith(".mat") for name in archive.namelist())
    for name in ("mlp_mimarisi.png", "egitim_loss.png", "test_top4_sonuclari.png"):
        assert (output / "teslim" / name).stat().st_size > 1000
    manifest = json.loads((output / "teslim/teslim_manifest.json").read_text())
    assert manifest["index_base"] == 1 and not manifest["header"]


def test_pf_panel_loads_results_without_touching_simulation(tmp_path):
    import tkinter as tk
    from src.config import Config
    from src.gui import App
    # Use the independently exercised test pipeline to create a small ready bundle.
    sources = tmp_path / "inputs"
    sources.mkdir()
    write_source(sources / "train_PF_SUS.csv", 20, seed=10)
    for i, (_, filename) in enumerate(TEST_ORDER, 11):
        write_source(sources / filename, 5, seed=i)
    output = tmp_path / "output"
    run_pf_pipeline(sources, output, PFConfig(epochs=1, patience=1, benchmark_warmups=1, benchmark_repeats=1),
                    expected_train_rows=20, expected_test_rows=5)
    root = tk.Tk()
    root.withdraw()
    try:
        app = App(root, Config())
        app.pf_panel.output.set(str(output))
        app.pf_panel.load_results()
        assert app.data is None
        assert len(app.pf_panel.tree.get_children()) == 3
        for view in ("Model mimarisi", "Eğitim / loss", "Test sonuçları"):
            app.pf_panel.view.set(view)
            app.pf_panel.show_figure()
            assert app.pf_panel.canvas is not None
        from tkinter import ttk
        replay = json.loads(Path("results/replay.json").read_text(encoding="utf-8"))
        app.pf_panel.show_replay(replay, Path("results"))
        window = next(child for child in app.pf_panel.winfo_children() if isinstance(child, tk.Toplevel))
        tabs = next(child for child in window.winfo_children()[0].winfo_children() if isinstance(child, ttk.Notebook))
        assert len(tabs.tabs()) == 3
        assert all(len(tree.get_children()) == 8 for tree in tabs.winfo_children())
    finally:
        root.destroy()
