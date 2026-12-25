# Model card | Remaining life

Use this benchmark to study ranking and error costs on FD001. It has no field validation. No dispatch, servicing or airworthiness decisions should rely on these outputs.

Training-only population standard deviation above 0.01 in source units keeps sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20 and 21. This unit-dependent heuristic must be revisited for other fleets. Each retained channel is standardized with fitting-engine moments. No unit ID, cycle index, setting or lifetime is an input.

A single 40-unit LSTM maps the final hidden state through a linear projection scaled by 50 and shifted by 65. Adam (0.003), batch 256, squared error, seed 42, 16 CPU epochs. Keep minimum validation RMSE. Loading life.pt with weights_only=True and scale.npz reproduces the saved endpoint estimates in the checkpoint test.

Ridge (alpha 10) and histogram gradient boosting (120 iterations, 15 leaves) see 42 features: latest reading, mean and last-five minus first-five mean per sensor. Their endpoint predictions ship in fleet.csv. Refit for new inputs. Predictions are bounded to 0-125. Healthy engines can look indistinguishable. A late estimate risks missed intervention.
