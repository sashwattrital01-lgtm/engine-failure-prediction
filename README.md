# Engine Failure Prediction | Flightline

**Gradient boosting caught 21 of 25 near-term failures in NASA's FD001 simulation.** The LSTM caught 18 but earned the lowest penalty for asymmetric errors.

[![CI](https://github.com/sashwattrital01-lgtm/engine-failure-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/sashwattrital01-lgtm/engine-failure-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-176b80)
[![Code license](https://img.shields.io/badge/code-MIT-167467)](LICENSE)

![Flightline showing the 100-engine index, ranked inspection queue and capacity curve](docs/assets/dashboard.png)

[Executive brief](reports/fd001_executive_brief.pdf) | [Decision memo](docs/business_case.md) | [Measured results](data/processed/results.json)

## At a glance

One endpoint per official test engine, 100 engines total. RMSE, MAE and signed bias are in cycles. Lower NASA scores favor fewer large errors, especially late warnings. ROC and average precision (stepwise PR area) rank the risk of failure within 30 cycles.

| Model | RMSE | MAE | R2 | Bias | NASA | ROC AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant 125 |64.62|51.62|-1.418|49.48|1502475.41|0.500|0.250|
| Ridge |17.49|14.01|0.823|1.42|562.80|**0.999**|**0.997**|
| Gradient boosting |**15.85**|**11.75**|**0.854**|1.41|422.20|0.994|0.981|
| LSTM |15.92|12.35|0.853|0.96|**398.33**|0.989|0.963|

## Which engines should a planner inspect?

**Flightline v0.2** lets you set a cycle cutoff and the number of available inspections. It sorts eligible engines by predicted remaining life, then engine ID. The model vote count shows how often Boost, Ridge and the LSTM agree. Predictions alone determine allocation. Actual outcomes are joined by unit ID for the replay.

Try Boost with a 30-cycle cutoff and 20 slots. Two of 22 flagged engines must wait. Increase capacity to 22 to recover the unrestricted result below. Export the full plan, including deferred and monitored units, without exposing future labels. The simulator compares models at the same capacity. The engine view shows the LSTM time series because the other models have endpoint scores only.

Flag estimates at or below 30 cycles. Boosting issued 22 alerts with one false alarm, 84% recall and 16 cycles of median remaining life among correct alerts. The LSTM issued 20 alerts with two false alarms, 72% recall and 14.5 cycles of median lead. Ridge ranked risk best yet missed 11 events at the same cutoff. A good ranking still needs a workable threshold.

The simulator charges 1 unit per inspection, 10 extra per false alert and 100 per miss. Boosting costs 432 units, the LSTM 740, and both constant 125 and run-to-failure 2500. **Illustrative assumptions only.** This assumes perfect intervention and ignores repeated alerts and downtime. Change the sliders to test the ranking. [Policy inputs](data/processed/fleet.csv)

## Design and limits

- NASA C-MAPSS FD001 has 100 training engines (20,631 rows) and 100 truncated test engines (13,096 rows). Each cycle provides three settings and 21 sensors.
- Reserve every fifth training engine for validation. Fit sensor selection and scaling on the other 80. Build 14,336 fitting and 3,395 validation windows of 30 cycles with 14 retained channels.
- Fit Ridge and histogram boosting on levels, means and changes. Select the PyTorch LSTM checkpoint by validation RMSE across 16 epochs. Training targets and predictions cap at 125. Test labels stay uncapped, including 11 above that ceiling.
- A single seed and split cannot establish that the narrow RMSE gap will persist. One simulated condition and one fault mode limit transfer. Never use this research dashboard for aircraft dispatch or maintenance authorization.

## Quickstart

Install uv and clone this repository. Run from its root.

~~~sh
uv sync --locked --python 3.11
uv run --offline streamlit run app.py
~~~

The snapshot, checkpoint, scaler and predictions ship with the code. Explore a test engine, compare its sensor history with reconstructed life, then change inspection costs. No source download is needed after sync.

~~~sh
docker build -t flightline .
docker run --rm -p 8501:8501 flightline
~~~

Open http://localhost:8501. To rebuild from source (curl and internet required for the first command), train and validate:

~~~sh
uv run python scripts/download_data.py
uv run python -m scripts.train
uv run python -m scripts.report
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
~~~

CPU math may vary by platform. Run `uv run python scripts/capture.py` with Chrome installed and port 8593 free to recapture the dashboard.

## Repository guide

[Core logic](src/fleet) implements engine windows, scoring, costs and the network. [Scripts](scripts) rebuild the [offline snapshot](data/processed) and report. [Tests](tests) check boundaries, causal inputs, predictions and scores. See the [model card](docs/model_card.md), [evaluation protocol](docs/evaluation_protocol.md) and [data card](docs/data_card.md).

## Data and attribution

A. Saxena and K. Goebel, Turbofan Engine Degradation Simulation Data Set, NASA Ames [PCoE repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) (2008). See also Saxena et al., [Damage propagation modeling for aircraft engine run-to-failure simulation](https://doi.org/10.1109/PHM.2008.4711414).

The [Hugging Face mirror](https://huggingface.co/datasets/DeveloperMindset123/CMAPSS_Jet_Engine_Simulated_Data) declares [Apache-2.0](docs/DATA-LICENSE.txt). The [manifest](data/processed/manifest.json) records raw checksums and retrieval dates. The MIT license applies to project code only.
