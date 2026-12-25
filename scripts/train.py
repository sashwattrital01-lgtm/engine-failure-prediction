import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from src.fleet.core import metrics, policy, scaler, split, summary, windows
from src.fleet.net import Life

root = Path("data/processed")
data = np.load(root / "fd001.npz")
fit, val = split(data["train"])
scale = scaler(fit)
print(scale[0] - 4, flush=True)
np.savez(root / "scale.npz", cols=scale[0], mean=scale[1], std=scale[2])


def batch(a):
    _, x, y = zip(*windows(a, scale))
    return np.concatenate(x), np.concatenate(y)


x, y = batch(fit)
v, w = batch(val)
models = {
    "Ridge": Ridge(alpha=10),
    "Boost": HistGradientBoostingRegressor(
        max_iter=120, max_leaf_nodes=15, early_stopping=False, random_state=42
    ),
}
for model in models.values():
    model.fit(summary(x), y)
torch.manual_seed(42)
torch.set_num_threads(3)
net = Life(x.shape[2])
opt = torch.optim.Adam(net.parameters(), lr=0.003)
best = np.inf
history = []
for epoch in range(16):
    for i in torch.randperm(len(x)).split(256):
        loss = (
            (net(torch.from_numpy(x[i.numpy()])) - torch.Tensor(y[i.numpy()])) ** 2
        ).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        score = np.sqrt(np.mean((net(torch.from_numpy(v)).numpy() - w) ** 2))
    history.append(score)
    print(epoch + 1, score, flush=True)
    if score < best:
        best = score
        state = copy.deepcopy(net.state_dict())
net.load_state_dict(state)
torch.save(state, root / "life.pt")
frames = []
for u, z, _ in windows(data["test"], scale):
    with torch.no_grad():
        pred = net(torch.tensor(z)).numpy().clip(0, 125)
    frames.append(
        pd.DataFrame({"unit": u, "cycle": np.arange(len(z)) + 30, "LSTM": pred})
    )
trace = pd.concat(frames)
trace.to_csv(root / "trace.csv", index=False)
end = trace.groupby("unit").last()
last = np.stack([z[-1] for _, z, _ in windows(data["test"], scale)])
for name, m in models.items():
    end[name] = m.predict(summary(last)).clip(0, 125)
end["Constant"] = 125.0
end["truth"] = data["RUL"]
end.to_csv(root / "fleet.csv")
truth = end.truth.values
result = {
    k: metrics(truth, end[k].values) for k in ["Constant", "Ridge", "Boost", "LSTM"]
}
report = {
    "scores": result,
    "validation": history,
    "policy": policy(truth, end.LSTM.values),
    "events": int(sum(truth <= 30)),
    "above_cap": int(sum(truth > 125)),
    "fit_windows": len(x),
    "val_windows": len(v),
}
(root / "results.json").write_text(json.dumps(report, indent=2))
print(report)
