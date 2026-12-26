"""Flightline · FD001 inspection planning and historical evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.fleet.display import board
from src.fleet.planner import ESTIMATORS, allocate, capacity_curve, evaluate

st.set_page_config(
    page_title="Flightline | FD001 inspection planning",
    layout="wide",
    page_icon=":material/flight:",
)
ROOT = Path(__file__).resolve().parent / "data/processed"
NAVY = "#143452"
BLUE = "#1461c6"
AMBER = "#bd520c"
TEAL = "#007667"


@st.cache_data
def read_fleet():
    return pd.read_csv(ROOT / "fleet.csv"), json.loads(
        (ROOT / "results.json").read_text()
    )


@st.cache_data
def histories():
    with np.load(ROOT / "fd001.npz") as data:
        return pd.read_csv(ROOT / "trace.csv"), data["test"]


def chart(fig, alt, height=310):
    fig.update_layout(
        height=height,
        margin={"l": 5, "r": 12, "t": 14, "b": 8},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color=NAVY,
        legend={"orientation": "h", "y": -0.25},
        hoverlabel={"bgcolor": NAVY, "font_color": "white"},
    )
    fig.update_xaxes(gridcolor="#e0e6ec", zeroline=False)
    fig.update_yaxes(gridcolor="#e0e6ec", zeroline=False)
    st.plotly_chart(fig, theme=None, alt=alt, config={"displayModeBar": False})


def engine_detail(fleet, plan):
    selected = st.selectbox(
        "Test engine",
        plan.unit.tolist(),
        format_func=lambda u: f"Engine {u:03d}",
        key="engine",
        bind="query-params",
    )
    row = plan.set_index("unit").loc[selected]
    true = float(fleet.set_index("unit").loc[selected, "truth"])
    trace, raw = histories()
    trace = trace.loc[trace.unit == selected].copy()
    trace["Actual"] = true + row.cycle - trace.cycle
    raw = raw[raw[:, 0] == selected]
    st.subheader(f"Engine {selected:03d}   /   {row.action}")
    with st.grid(columns=4, min_column_width=155):
        st.metric("Last cycle", int(row.cycle))
        st.metric(f"{row.model} estimate", f"{row.estimate:.1f} cycles")
        st.metric("Actual remaining", f"{true:.0f} cycles")
        st.metric("Models flagging", f"{int(row.votes)} / 3")
    left, right = st.columns([1.35, 1])
    with (
        left,
        st.card(
            "Remaining life",
            caption="LSTM estimates start after the first 30 observations.",
        ),
    ):
        fig = px.line(
            trace,
            x="cycle",
            y=["LSTM", "Actual"],
            labels={"value": "Cycles left", "cycle": "Cycle", "variable": ""},
            color_discrete_sequence=[BLUE, TEAL],
        )
        fig.add_hline(y=30, line_color=AMBER, line_dash="dot")
        chart(
            fig,
            "LSTM track compared with actual remaining life reconstructed from the endpoint label.",
        )
        st.caption(
            "The other models have endpoint predictions only. The dotted line marks the 30-cycle failure horizon."
        )
    with right, st.card("Telemetry", caption="Raw sensor values by cycle"):
        sensor = st.selectbox(
            "Sensor channel",
            [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21],
            index=2,
            key="sensor",
        )
        fig = px.line(
            x=raw[:, 1],
            y=raw[:, sensor + 4],
            labels={"x": "Cycle", "y": f"Sensor {sensor}"},
            color_discrete_sequence=[TEAL],
        )
        chart(fig, f"Sensor {sensor} history for engine {selected}.", 240)
    trace[f"sensor_{sensor}"] = trace.cycle.map(
        pd.Series(raw[:, sensor + 4], index=raw[:, 1])
    )
    st.download_button(
        "Export cycle history",
        trace.to_csv(index=False),
        f"engine-{selected:03d}.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )


def overview(fleet, plan, model, summary):
    left, right = st.columns([2.45, 1], gap="medium")
    deferred = int((plan.action == "Defer").sum())
    with left:
        st.image(
            board(plan),
            width="stretch",
            alt=f"Sorted by engine ID. {summary['alerts']} selected for inspection, {deferred} deferred, {len(plan) - summary['alerts'] - deferred} monitored. See the queue below for IDs.",
        )
    with right:
        st.subheader(f"{summary['alerts']} inspections assigned")
        st.write(
            f"**{deferred} deferred** by capacity. Lower estimates take priority. Engine ID breaks ties."
        )
        st.caption("Replay against the official 30-cycle outcomes")
        st.write(
            f"Missed failures **{summary['missed']}** · Early alerts **{summary['false']}**"
        )
        st.download_button(
            "Export inspection plan",
            plan.to_csv(index=False, float_format="%.4f"),
            f"fd001-{model}-plan.csv",
            mime="text/csv",
            icon=":material/download:",
            type="primary",
            on_click="ignore",
        )
    st.divider()
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Inspection queue")
        view = st.segmented_control(
            "Show engines",
            ["Flagged", "Deferred", "All engines"],
            default="Flagged",
            required=True,
            key="filter",
            label_visibility="collapsed",
        )
        rows = (
            plan
            if view == "All engines"
            else plan[plan.action == "Defer"]
            if view == "Deferred"
            else plan[plan.action != "Monitor"]
        )
        if not rows.empty:
            st.dataframe(
                rows[["unit", "action", "estimate", "votes", "cycle"]],
                hide_index=True,
                height=282,
                alt="Engines ranked by predicted life with inspection status and three-model vote count.",
                column_config={
                    "unit": st.column_config.NumberColumn("Engine", format="%03d"),
                    "estimate": st.column_config.NumberColumn(
                        "Cycles left", format="%.1f"
                    ),
                    "cycle": "Last cycle",
                    "action": "Action",
                    "votes": st.column_config.ProgressColumn(
                        "Model votes", min_value=0, max_value=3, format="%d / 3"
                    ),
                },
            )
        else:
            st.info(
                "No engines match this view. Select All engines to see every prediction."
            )
        st.caption(
            "Votes count Boost, LSTM and Ridge estimates at or below the cutoff. They do not change the queue."
        )
    with right:
        st.subheader("What another slot buys")
        curve = capacity_curve(plan, fleet)
        fig = px.line(
            curve,
            x="slots",
            y=["caught", "missed"],
            labels={
                "slots": "Inspections assigned",
                "value": "Engines due within 30 cycles",
                "variable": "",
            },
            color_discrete_sequence=[TEAL, AMBER],
            markers=True,
        )
        fig.update_traces(marker_size=5)
        fig.add_vline(
            x=summary["alerts"], line_width=1, line_dash="dot", line_color=NAVY
        )
        chart(
            fig,
            "Caught and missed failures as the number of allocated inspections increases up to the cutoff.",
            320,
        )
        st.caption(
            "The vertical marker shows your current allocation. Capacity above the number flagged has no effect."
        )


def benchmark(fleet, results, model, cut):
    st.subheader("How close were the estimates?")
    data = fleet.assign(Error=fleet[model] - fleet.truth)
    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            data,
            x="truth",
            y=model,
            hover_name="unit",
            color=np.where(data[model] <= cut, "Flagged", "Monitor"),
            color_discrete_map={"Flagged": AMBER, "Monitor": BLUE},
            labels={
                "truth": "Actual remaining cycles",
                model: "Predicted cycles",
                "color": "",
            },
        )
        fig.update_traces(marker_size=9)
        fig.add_shape(
            type="line", x0=0, y0=0, x1=145, y1=145, line={"dash": "dot", "color": NAVY}
        )
        fig.add_hline(y=cut, line_color=AMBER, line_width=1)
        chart(
            fig,
            "Above the diagonal the model overestimates remaining life. The horizontal line shows your cutoff before capacity limits.",
        )
    with right:
        fig = px.histogram(
            data,
            x="Error",
            nbins=18,
            labels={"Error": "Predicted minus actual cycles"},
            color_discrete_sequence=[BLUE],
        )
        fig.update_layout(bargap=0.08, yaxis_title="Engines")
        fig.add_vline(x=0, line_color=AMBER)
        chart(fig, "Positive errors extend the estimated time to failure.")
    st.dataframe(
        pd.DataFrame(results["scores"]).T.round(3),
        alt="All four models on 100 official endpoints. Boost minimizes RMSE, the LSTM minimizes NASA penalty.",
    )
    st.caption(
        "The NASA score penalizes late warnings more heavily. AUC and AP rank risk by negative predicted life. The table is independent of capacity."
    )


def simulator(fleet, slots, cut):
    st.subheader("Cost of the same policy across models")
    st.write(
        "Set illustrative costs per action. Each timely inspection is assumed to prevent a failure. Change the capacity or cutoff above to replay every strategy."
    )
    a, b, c = st.columns(3)
    i = a.slider("Inspection", 0, 20, 1, key="inspection")
    e = b.slider("Early replacement premium", 0, 100, 10, key="early")
    m = c.slider("Missed failure", 0, 500, 100, key="miss")
    rows = {
        k: evaluate(allocate(fleet, k, cut, slots), fleet, i, e, m) for k in ESTIMATORS
    }
    rows["Run to failure"] = evaluate(allocate(fleet, "Constant", 0, 0), fleet, i, e, m)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["cost per engine"] = table.cost / len(fleet)
    st.dataframe(
        table.round(3),
        alt="Costs, alerts and misses at current inspection capacity for four models and run to failure.",
    )
    st.caption(
        "Total cost = inspections × inspection cost + false alerts × premium + misses × failure cost. Lead is median actual life among correct alerts. These are simulated costs."
    )
    st.download_button(
        "Export policy comparison",
        table.assign(
            capacity=slots, cutoff=cut, inspection_cost=i, premium=e, miss_cost=m
        ).to_csv(),
        "inspection-costs.csv",
        mime="text/csv",
        on_click="ignore",
    )


def main():
    st.caption(
        "FLIGHTLINE     /     NASA C-MAPSS     /     FD001     •     SIMULATED FLEET"
    )
    st.title("Turbofan inspection planner")
    fleet, results = read_fleet()
    a, b, c = st.columns([1.3, 1, 1], gap="medium")
    model = a.segmented_control(
        "Life estimate",
        ESTIMATORS,
        default="Boost",
        required=True,
        key="model",
        bind="query-params",
    )
    cut = b.slider(
        "Flag at or below (cycles)", 0, 125, 30, key="cut", bind="query-params"
    )
    slots = c.slider(
        "Available inspection slots",
        0,
        len(fleet),
        20,
        key="slots",
        bind="query-params",
    )
    plan = allocate(fleet, model, cut, slots)
    report = evaluate(plan, fleet)
    views = st.tabs(
        [
            "Fleet overview",
            "Engine detail",
            "Decision simulator",
            "Benchmark",
            "Method & limits",
        ],
        key="view",
        on_change="rerun",
        bind="query-params",
    )
    for idx, tab in enumerate(views):
        if not tab.open:
            continue
        with tab:
            if idx == 0:
                overview(fleet, plan, model, report)
            elif idx == 1:
                engine_detail(fleet, plan)
            elif idx == 2:
                simulator(fleet, slots, cut)
            elif idx == 3:
                benchmark(fleet, results, model, cut)
            else:
                st.subheader("How the replay works")
                st.write(
                    "NASA simulated one operating condition and one fault mode. Every fifth training engine is reserved for validation. Scaling uses fitting engines only. The LSTM reads 30 cycles of 14 sensors. Predictions stop at 125 cycles. Test labels retain the original uncapped remaining life."
                )
                st.write(
                    "A unit qualifies when its forecast is at or below your cutoff. Only the lowest forecasts fit into the queue. Official outcomes enter the evaluation after allocation. Misses include both deferred engines and unflagged failures within 30 cycles."
                )
                st.warning(
                    "Research simulation only. This replay cannot establish field reliability, intervention effects or certification. Do not use it for aircraft dispatch."
                )
    st.caption(
        f"FD001    /    {len(fleet)} test engines    ·    {results['events']} failures within 30 cycles    ·    One endpoint per engine"
    )


if __name__ == "__main__":
    main()
