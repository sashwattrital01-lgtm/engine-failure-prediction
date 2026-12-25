import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.fleet.core import policy

st.set_page_config(page_title="Flightline | FD001", layout="wide")
root = Path("data/processed")
f = pd.read_csv(root / "fleet.csv")
r = json.loads((root / "results.json").read_text())
y = f.truth.values
p = f.LSTM.values
q = policy(y, p)
mint = "#52dec2"
gold = "#ffb968"
st.caption(
    "FLIGHTLINE     /     NASA C-MAPSS     /     FD001                                      RESEARCH SIMULATION"
)
st.title("Turbofan health monitor")
fleet, detail, sim, bench, method = st.tabs(
    [
        "Fleet overview",
        "Engine detail",
        "Decision simulator",
        "Benchmark",
        "Method & limits",
    ]
)


def chart(fig, alt):
    fig.update_layout(
        height=345, margin={"l": 10, "r": 15, "t": 12, "b": 10}, showlegend=False
    )
    st.plotly_chart(fig, theme=None, alt=alt)


px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = [mint, gold]
with fleet:
    st.write(
        "**LSTM**  /  Last observed cycle per engine  /  Amber marks predictions of 30 cycles or less."
    )
    for col, (label, value) in zip(
        st.columns(5),
        [
            ("Test engines", len(y)),
            ("RMSE / cycles", f"{r['scores']['LSTM']['RMSE']:.2f}"),
            ("Alerts", q["alerts"]),
            ("Missed failures", q["missed"]),
            ("Recall", f"{q['recall']:.1%}"),
        ],
    ):
        col.metric(label, value, border=True)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Remaining life by engine")
        fig = px.scatter(
            f,
            x="truth",
            y="LSTM",
            hover_name="unit",
            color=np.where(p <= 30, "Alert", "Monitor"),
            color_discrete_map={"Alert": gold, "Monitor": mint},
            labels={"truth": "Actual cycles remaining", "LSTM": "Predicted cycles"},
        )
        fig.update_traces(marker_size=10)
        fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=145,
            y1=145,
            line={"dash": "dot", "color": "#93a5b6"},
        )
        fig.add_hline(y=30, line_color=gold, line_width=1)
        chart(
            fig,
            "Dashed diagonal indicates perfect estimates. Amber points fall at or below the alert threshold.",
        )
    with right:
        st.subheader("Prediction error")
        fig = px.histogram(
            x=p - y, labels={"x": "Predicted minus actual cycles"}, nbins=18
        )
        fig.update_layout(bargap=0.08, yaxis_title="Engines")
        fig.add_vline(x=0, line_color=gold)
        chart(
            fig, "Positive errors overestimate remaining life and can delay inspection."
        )
    st.caption(
        "Above the diagonal, the model gives the engine too much time. The dotted line marks perfect prediction."
    )
with detail:
    unit = st.selectbox("Test engine", f.unit, index=int(np.argmin(y)))
    sensor = st.selectbox(
        "Sensor", [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21], index=2
    )
    z = np.load(root / "fd001.npz")["test"]
    z = z[z[:, 0] == unit]
    tr = pd.read_csv(root / "trace.csv").query("unit == @unit").copy()
    tr["Actual"] = y[unit - 1] + len(z) - tr.cycle
    st.write(
        "Teal shows LSTM estimates from cycle 30. Amber reconstructs history from the official endpoint label."
    )
    chart(
        px.line(
            tr, x="cycle", y=["LSTM", "Actual"], labels={"value": "Cycles remaining"}
        ),
        "Historical estimates and reconstructed actual remaining life.",
    )
    chart(
        px.line(
            x=z[:, 1],
            y=z[:, sensor + 4],
            labels={"x": "Cycle", "y": f"Sensor {sensor}"},
        ),
        "Raw sensor measurements for this engine.",
    )
with sim:
    st.subheader("Inspection budget")
    st.write(
        "Illustrative cost units per action. Assume inspection prevents every detected failure. Horizon stays fixed at 30 cycles."
    )
    a, b, c, d = st.columns(4)
    t = a.slider("Alert cutoff (cycles)", 0, 125, 30)
    i = b.slider("Inspection", 0, 20, 1)
    e = c.slider("Early replacement premium", 0, 100, 10)
    m = d.slider("Missed failure", 0, 500, 100)
    rows = {
        k: policy(y, f[k].values, t, i, e, m)
        for k in ["LSTM", "Boost", "Ridge", "Constant"]
    }
    rows["Run to failure"] = policy(y, p, -1, i, e, m)
    table = pd.DataFrame(rows).T
    table["cost per engine"] = table.cost / len(y)
    st.table(table.round(3))
    st.caption(
        "Lead is median true cycles remaining among correct alerts. Cost = alerts x inspection + false alerts x premium + misses x failure. No realized savings."
    )
with bench:
    st.table(pd.DataFrame(r["scores"]).T.round(3))
    st.write(
        "Lower NASA score is better. Bias is prediction minus truth. AUC and average precision (AP) rank risk using negative predicted life."
    )
    st.write(f"{r['events']} of 100 engines have at most 30 cycles left.")
with method:
    st.subheader("One operating condition, one fault mode")
    st.write(
        "NASA simulated degradation. Every fifth training unit is reserved for validation. Standardization uses only fitting engines. The LSTM reads 30 cycles of 14 sensors. Predictions stop at 125 cycles, while evaluation retains the original test labels."
    )
    st.write(
        "This replay cannot establish field reliability, intervention effects or certification. Do not use it to dispatch aircraft."
    )
