from itertools import combinations

import numpy as np
import pytest

from src.config import Config
from src.data import group_split, load_dataset
from src.demo import synthetic_demo, teacher_scores
from src.features import features
from src.simulation import (build_simulation, exhaustive_users, greedy_users, rate_from_gains,
                            simulated_dataset, simulation_sum_rate, sus_users, zf_gains)
from src.training import Predictor
from src.visuals import channel_statistics, scenario_figure


def direct_precoder_rate(H, snr_db):
    """Independent signal-domain computation, including power and interference."""
    S = len(H)
    W = np.linalg.pinv(H)
    W /= np.linalg.norm(W, axis=0, keepdims=True)
    V = np.sqrt(10 ** (snr_db / 10) / S) * W
    effective = np.abs(H @ V) ** 2
    signal = np.diag(effective)
    interference = effective.sum(axis=1) - signal
    np.testing.assert_allclose(np.linalg.norm(V) ** 2, 10 ** (snr_db / 10), rtol=1e-12)
    return float(np.log2(1 + signal / (1 + interference)).sum())


def test_zf_orthogonal_closed_form():
    config = Config(M=4, K=4, S=3)
    H = np.eye(4, dtype=complex)
    rate = simulation_sum_rate(H, [0, 1, 2], 10., config)
    assert rate == pytest.approx(3 * np.log2(1 + 10 / 3))
    np.testing.assert_allclose(zf_gains(H[:3]), np.ones(3))


def test_zf_matches_independent_signal_model():
    rng = np.random.default_rng(8)
    channels = rng.normal(size=(6, 3, 4)) + 1j * rng.normal(size=(6, 3, 4))
    vectorized = rate_from_gains(zf_gains(channels), 15.)
    for rate, H in zip(vectorized, channels):
        assert rate == pytest.approx(direct_precoder_rate(H, 15.), rel=1e-11)


def test_exhaustive_matches_every_independent_candidate():
    rng = np.random.default_rng(15)
    H = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    subsets = list(combinations(range(5), 2))
    expected = max(subsets, key=lambda ids: direct_precoder_rate(H[list(ids)], 10.))
    assert exhaustive_users(H, 10., 2) == list(expected)


def test_phase_rotation_and_unitary_antenna_invariance():
    rng = np.random.default_rng(2)
    H = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, 3))[:, None]
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    np.testing.assert_allclose(zf_gains(H), zf_gains(phase * H @ Q), rtol=1e-11)


def test_rank_deficiency_and_sus_fallback():
    H = np.ones((8, 4), dtype=complex)
    assert simulation_sum_rate(H, [0, 1, 2], 10., Config()) == 0
    for users in (sus_users(H, 3), greedy_users(H, 10., 3), exhaustive_users(H, 10., 3)):
        assert len(set(users)) == 3
    assert exhaustive_users(H, 10., 3) == [0, 1, 2]


def test_simulation_dataset_reproducible_and_grouped():
    config = Config()
    data = simulated_dataset(config, groups=20, snr_levels=(0., 10., 20.))
    again = simulated_dataset(config, groups=20, snr_levels=(0., 10., 20.))
    assert data.provenance == "synthetic_simulation"
    assert data.fingerprint() == again.fingerprint()
    np.testing.assert_array_equal(data.H[0], data.H[1])
    assert (data.selected_mask.sum(axis=1) == config.S).all()
    assert (np.diff(data.reference_sum_rate.reshape(-1, 3), axis=1) > 0).all()
    for i in range(len(data.H)):
        users = np.flatnonzero(data.selected_mask[i]).tolist()
        assert simulation_sum_rate(data.H[i], users, data.snr_db[i], config) == pytest.approx(data.reference_sum_rate[i])
    split = group_split(data, config.seed)
    sets = [set(data.group_id[ids]) for ids in split.values()]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]


def test_toy_demo_has_learnable_rule_and_no_rates():
    data = synthetic_demo(Config(), groups=10, snr_levels=(0., 20.))
    scores = teacher_scores(data.H, data.snr_db)
    for i in range(len(data.H)):
        expected = np.sort(np.argsort(-scores[i])[:3])
        np.testing.assert_array_equal(np.flatnonzero(data.selected_mask[i]), expected)
    assert data.reference_sum_rate is None


def test_channel_visuals_handle_zero_and_reject_stale_prediction():
    energy, power, correlation = channel_statistics(np.zeros((8, 4), dtype=complex))
    assert not energy.any() and not power.any() and not correlation.any()
    data = synthetic_demo(Config(), groups=7)
    with pytest.raises(ValueError, match="uyuşmuyor"):
        scenario_figure(data, 0, dict(sample_id="wrong", scenario_hash="stale"))


def test_channel_features_include_expected_power_and_correlations():
    config = Config(M=2, K=3, S=2, feature_set="channel")
    H = np.array([[[1, 0], [0, 2], [1j, 0]]])
    values = features(H, np.array([10.]), config.feature_set)
    assert values.shape == (1, config.input_size)
    np.testing.assert_allclose(values[0, -6:], [1, 4, 1, 0, 1, 0])
    assert Config(feature_set="channel").input_size == 101


def test_simulation_bundle_end_to_end(tmp_path):
    config = Config(epochs=2, patience=1)
    summary = build_simulation(config, tmp_path, groups=10, snr_levels=(0., 10.))
    assert summary["samples"] == 20
    assert summary["ml_metrics"]["average_sum_rate"] > 0
    assert 0 <= summary["ml_metrics"]["optimality_gap_percent"] <= 100
    data = load_dataset(tmp_path / "data/wireless_simulation.npz", config)
    predictor = Predictor(tmp_path / "model/model.pt")
    assert len(predictor.test_data(data).H) == summary["test_samples"]
    for name in ("channel_overview.png", "dataset_overview.png", "training_dashboard.png", "comparison_dashboard.png", "sum_rate_vs_snr.png"):
        assert (tmp_path / "visuals" / name).stat().st_size > 1000


def test_simulation_dashboard_load_and_view(tmp_path):
    import tkinter as tk
    from src.gui import App
    config = Config(epochs=1, patience=1)
    build_simulation(config, tmp_path, groups=7, snr_levels=(0., 10.))
    root = tk.Tk()
    root.withdraw()
    try:
        app = App(root, config)
        app.dashboard._load_bundle(tmp_path)
        assert app.data.provenance == "synthetic_simulation"
        assert app.dashboard.predictor is not None
        assert app.dashboard.report["by_snr"]
        for mode in ("Senaryo", "Veri seti", "Eğitim", "Karşılaştırma", "SNR analizi"):
            app.dashboard.view.set(mode)
            app.dashboard.redraw()
            assert app.dashboard.canvas is not None
        app.dashboard.step(1)
        assert app.dashboard.sample_no.get() == "2"
    finally:
        root.destroy()
