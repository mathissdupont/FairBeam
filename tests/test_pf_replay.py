from pathlib import Path

import numpy as np
import pytest

from src.pf_replay import (ALL_GROUPS, SHORTLIST_GROUPS, best_group, channels, group_rates,
                           metrics, replay, sus)
from src.pf_sus import PFTable, read_pf_csv


def test_group_rates_match_independent_active_set():
    rng = np.random.default_rng(9)
    h = rng.normal(size=(10, 4)) + 1j * rng.normal(size=(10, 4))
    h[0] *= 0.01
    actual = group_rates(h, ALL_GROUPS)
    assert len(actual) == 210 and len(SHORTLIST_GROUPS) == 15
    assert (actual[:, 0] == 0).any()
    for users, row in zip(ALL_GROUPS, actual):
        g = h[users]
        w = g.conj().T @ np.linalg.inv(g @ g.conj().T + 1e-12 * np.eye(4))
        floors = np.sum(np.abs(w) ** 2, axis=0)
        active = list(range(4))
        power = np.zeros(4)
        while active:
            level = (10 + sum(floors[active])) / len(active)
            weakest = max(active, key=lambda i: floors[i])
            if level > floors[weakest]:
                power[active] = level - floors[active]
                break
            active.remove(weakest)
        assert power.sum() == pytest.approx(10)
        np.testing.assert_allclose(row, np.log2(1 + power / floors), atol=1e-9)


def test_exact_objectives_and_jain():
    groups = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    rates = np.array([[1., 1., 1., 5.], [1., 1., 1., 2.]])
    history = np.ones(10)
    history[4] = 0.1
    np.testing.assert_array_equal(best_group(groups, rates), groups[0])
    np.testing.assert_array_equal(best_group(groups, rates, history), groups[1])
    assert metrics(np.eye(10))["jain"] == pytest.approx(1)
    assert metrics(np.eye(10)[:1])["jain"] == pytest.approx(0.1)


def test_matlab_order_and_pf_labels():
    table = read_pf_csv("outputs/pf_sus/inputs/test_m1.csv", 1500)
    for h, x, label in zip(channels(table.X[:20]), table.X, table.Y):
        np.testing.assert_array_equal(np.sort(sus(h, x[90:])), np.flatnonzero(label))
    table.X[0, 80] += 1
    with pytest.raises(ValueError, match="norm"):
        channels(table.X)


class DummyPredictor:
    def __init__(self):
        self.history = []

    def predict(self, x):
        if len(x) == 1:
            self.history.append(x[0, 90:].copy())
        return np.tile([0, 1, 2, 3], (len(x), 1))

    def transform(self, x):
        return x

    def predict_proba(self, x):
        return np.ones((len(x), 10))


def test_closed_loop_and_upper_bound():
    raw = read_pf_csv("outputs/pf_sus/inputs/test_m1.csv")
    data = PFTable(raw.X[:5], raw.Y[:5], Path("test"), raw.sha256)
    predictor = DummyPredictor()
    recorded = predictor.predict(data.X)
    report, choices = replay(data, predictor, recorded)
    assert report["max_history_error"] < 1e-7
    assert all(row["rate_gap_percent"] >= -1e-10 for row in report["methods"].values())
    assert (choices["hybrid"] < 6).all()
    history = data.X[0, 90:].copy()
    for state, h in zip(predictor.history[-5:], channels(data.X)):
        np.testing.assert_allclose(state, history)
        history *= 0.98
        history[:4] += group_rates(h, recorded[0]) / 50
    assert not np.allclose(predictor.history[-1], data.X[-1, 90:])
    data.X[1, 90] += 1e-4
    with pytest.raises(ValueError, match="geçmişi"):
        replay(data, predictor, recorded)
