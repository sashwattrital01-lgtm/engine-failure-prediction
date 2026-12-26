from pathlib import Path

import pandas as pd
import pytest

from fleet.core import policy
from fleet.planner import ESTIMATORS, allocate, capacity_curve, evaluate

F = pd.read_csv(Path("data/processed/fleet.csv"))


@pytest.mark.parametrize("model", ESTIMATORS)
def test_unlimited_matches_original(model):
    plan = allocate(F, model, 30, len(F))
    assert evaluate(plan, F) == policy(F.truth.values, F[model].values)


def test_capacity_and_no_leakage():
    plan = allocate(F, "Boost", 30, 10)
    assert (plan.action == "Inspect").sum() == 10
    assert (plan.action == "Defer").sum() == 12
    assert "truth" not in plan
    pd.testing.assert_frame_equal(
        plan, allocate(F.drop(columns="truth").sample(frac=1), "Boost", 30, 10)
    )
    assert evaluate(plan, F) == evaluate(plan, F.iloc[::-1])


def test_break_ties_by_unit():
    plan = allocate(F.iloc[::-1], "Constant", 125, 3)
    assert list(plan.unit[plan.action == "Inspect"]) == [1, 2, 3]


def test_no_slots():
    out = evaluate(allocate(F, "LSTM", 30, 0), F)
    assert out["missed"] == 25 and out["cost"] == 2500 and out["alerts"] == 0


def test_curve_agrees_with_each_plan():
    curve = capacity_curve(allocate(F, "LSTM", 30, 12), F)
    for row in curve.itertuples():
        result = evaluate(allocate(F, "LSTM", 30, row.slots), F)
        assert row.missed == result["missed"]
        assert row.false == result["false"]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        allocate(F, "truth", 30, 5)
    with pytest.raises(ValueError):
        allocate(F, "Boost", 30, -1)
    with pytest.raises(ValueError):
        allocate(pd.concat([F, F]), "Boost", 30, 4)
