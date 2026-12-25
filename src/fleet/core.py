import numpy as np
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score


def split(a):
    mask = a[:, 0] % 5 != 0
    return a[mask], a[~mask]


def scaler(a):
    cols = np.flatnonzero(a[:, 5:].std(0) > 0.01) + 5
    return cols, a[:, cols].mean(0), a[:, cols].std(0)


def windows(a, scale):
    cols, mean, std = scale
    for u in np.unique(a[:, 0]):
        b = a[a[:, 0] == u]
        z = ((b[:, cols] - mean) / std).astype("float32")
        x = np.lib.stride_tricks.sliding_window_view(z, 30, axis=0).transpose(0, 2, 1)
        yield int(u), x, np.minimum(125, b[-1, 1] - b[29:, 1])


def summary(x):
    return np.hstack([x[:, -1], x.mean(1), x[:, -5:].mean(1) - x[:, :5].mean(1)])


def nasa(d):
    return np.expm1(np.where(d < 0, -d / 13, d / 10)).sum()


def metrics(y, p):
    d = p - y
    return {
        "n": len(y),
        "RMSE": np.sqrt(np.mean(d**2)),
        "MAE": np.abs(d).mean(),
        "R2": r2_score(y, p),
        "NASA": nasa(d),
        "bias": d.mean(),
        "AUC": roc_auc_score(y <= 30, -p),
        "AP": average_precision_score(y <= 30, -p),
    }


def policy(y, p, t=30, inspect=1, early=10, miss=100):
    alert = p <= t
    due = y <= 30
    hit = alert & due
    false = int(sum(alert & ~due))
    missed = int(sum(~alert & due))
    return {
        "alerts": int(alert.sum()),
        "false": false,
        "missed": missed,
        "recall": float(hit.sum() / due.sum()) if due.any() else None,
        "lead": float(np.median(y[hit])) if hit.any() else None,
        "cost": int(alert.sum()) * inspect + false * early + missed * miss,
    }
