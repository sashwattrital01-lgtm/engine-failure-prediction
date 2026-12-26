"""Allocate finite inspection slots using endpoint forecasts alone."""

import numpy as np
import pandas as pd

from .core import policy

ESTIMATORS = ("Boost", "LSTM", "Ridge", "Constant")


def allocate(fleet, model, cutoff, slots):
    """Rank qualifying units by estimated life, then ID. Never use outcome labels."""
    if model not in ESTIMATORS:
        raise ValueError("Unknown forecast")
    if not isinstance(slots, (int, np.integer)) or slots < 0 or slots > len(fleet):
        raise ValueError("Invalid inspection capacity")
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("Invalid life threshold")
    data = fleet.loc[:, ["unit", "cycle", *ESTIMATORS]].copy()
    if data.unit.duplicated().any() or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Expected one complete forecast per engine")
    data["estimate"] = data[model]
    data["votes"] = (data[list(ESTIMATORS[:3])] <= cutoff).sum(axis=1)
    data = data.sort_values(["estimate", "unit"], ignore_index=True)
    eligible = data.estimate <= cutoff
    data["action"] = np.select(
        [eligible & (data.index < slots), eligible],
        ["Inspect", "Defer"],
        default="Monitor",
    )
    data["priority"] = pd.Series(data.index + 1).where(eligible).astype("Int64")
    data["model"] = model
    data["cutoff"] = cutoff
    data["slots"] = slots
    return data


def evaluate(plan, fleet, inspect=1, early=10, miss=100):
    """Score a completed queue against the official endpoint label by engine ID."""
    actual = fleet.set_index("unit", verify_integrity=True).truth.reindex(plan.unit)
    if actual.isna().any() or len(plan) != len(fleet) or not plan.unit.is_unique:
        raise ValueError("Engine IDs must match")
    # policy compares a number to a cutoff. Zero selects an inspection.
    return policy(
        actual.to_numpy(),
        (plan.action != "Inspect").astype(int).to_numpy(),
        0,
        inspect,
        early,
        miss,
    )


def capacity_curve(plan, fleet):
    """Compute hits and misses for every possible capacity in a single pass."""
    ranked = plan.loc[plan.action != "Monitor"]
    truth = fleet.set_index("unit").truth
    hits = np.r_[0, (truth.loc[ranked.unit].to_numpy() <= 30).cumsum()]
    return pd.DataFrame(
        {
            "slots": np.arange(len(hits)),
            "caught": hits,
            "missed": int((truth <= 30).sum()) - hits,
            "false": np.arange(len(hits)) - hits,
        }
    )
