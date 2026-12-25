import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fleet.core import metrics, nasa, policy, scaler, split, summary, windows
from fleet.net import Life

data = np.load("data/processed/fd001.npz")
a, b = split(data["train"])
s = scaler(a)
f = pd.read_csv("data/processed/fleet.csv")
y = f.truth.values
p = f.LSTM.values
r = json.loads(Path("data/processed/results.json").read_text())


def test_shape():
    assert data["train"].shape == (20631, 26)
    assert data["test"].shape == (13096, 26)


def test_units():
    assert len(set(a[:, 0])) == 80 and len(set(b[:, 0])) == 20
    assert set(a[:, 0]).isdisjoint(b[:, 0])


def test_cycles():
    for part in ["train", "test"]:
        z = data[part]
        for i in range(1, 101):
            c = z[z[:, 0] == i, 1]
            np.testing.assert_array_equal(c, np.arange(1, len(c) + 1))


def test_selection():
    assert (s[0] - 4).tolist() == [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]


def test_fit_only():
    saved = np.load("data/processed/scale.npz")
    for k, x in zip(["cols", "mean", "std"], s):
        np.testing.assert_allclose(saved[k], x)


def test_windows():
    for u, x, t in windows(a, s):
        assert x.shape == ((a[:, 0] == u).sum() - 29, 30, 14)
        assert t[-1] == 0 and t.max() <= 125


def test_causal():
    z = a.copy()
    z[30:, 5:] += 10
    np.testing.assert_array_equal(next(windows(z, s))[1][0], next(windows(a, s))[1][0])


def test_trend():
    x = np.arange(30).reshape(1, 30, 1)
    np.testing.assert_allclose(summary(x), [[29, 14.5, 25]])


def test_penalty():
    assert np.isclose(nasa(np.array([-13, 10, 0])), 2 * np.expm1(1))


def test_late():
    assert nasa(np.array([5])) > nasa(np.array([-5]))


def test_threshold():
    q = policy(np.array([30, 31, 10]), np.array([30, 2, 31]))
    assert q == {
        "alerts": 2,
        "missed": 1,
        "false": 1,
        "cost": 112,
        "lead": 30,
        "recall": 0.5,
    }


def test_no_alert():
    assert policy(y, p, -1)["lead"] is None


def test_order():
    np.testing.assert_array_equal(y, data["RUL"])
    np.testing.assert_array_equal(f.unit, np.arange(1, 101))


def test_scores():
    for name, row in r["scores"].items():
        for k, v in metrics(y, f[name].values).items():
            assert np.isclose(v, row[k], atol=0.0001)


def test_checkpoint():
    m = Life(14)
    m.load_state_dict(
        torch.load("data/processed/life.pt", map_location="cpu", weights_only=True)
    )
    x = np.stack([z[-1] for _, z, _ in windows(data["test"], s)])
    with torch.no_grad():
        np.testing.assert_allclose(
            m(torch.tensor(x)).clip(0, 125).numpy(), p, atol=0.001
        )
