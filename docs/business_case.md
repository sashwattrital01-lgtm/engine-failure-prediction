# Decision memo | Which engines merit inspection?

Use boosting as the candidate for a second simulation study. At the preset 30-cycle cutoff it flags 22 engines, including 21 of 25 positives. The LSTM flags 20 and catches 18. Ridge ranks risk well but misses 11 at this cutoff. Ranking quality alone does not determine workload.

| Policy | Alerts | False | Missed | Recall | Median lead | Scenario units |
|---|---:|---:|---:|---:|---:|---:|
| Run to failure |0|0|25|0%|-|2500|
| Constant 125 |0|0|25|0%|-|2500|
| Ridge |14|0|11|56%|10.5|1114|
| Boost |22|1|4|84%|16|432|
| LSTM |20|2|7|72%|14.5|740|

Illustrative units only. Each alert costs 1, each unnecessary early replacement adds 10 and each missed event costs 100. Assume perfect preventive action and ignore common maintenance costs. Divide totals by 100 for sample mean cost. This one-shot replay excludes capacity, downtime, repeated alarms and imperfect inspections. These figures are not measured savings.

Next, agree on a workload limit with planners and tune the cutoff on separate validation endpoints. Freeze it before a multi-regime holdout. Measure first-warning lead and repeat inspections before considering field evaluation.
