# Evaluation protocol

Reserve training IDs divisible by five for validation before normalization or windowing. Fit on the other 80 units. Every 30-cycle window ends at t with target min(125, failure cycle - t). Stride one weights longer histories more. Validation compares raw network outputs to capped targets across all validation windows, so it measures a different distribution from endpoint evaluation.

Freeze the checkpoint before reading test outcomes. For each official test unit, score only the last window against its uncapped label. Earlier test predictions are for replay only. Their displayed truth adds the distance to the endpoint to its label.

With d = prediction minus truth, report mean d (bias), mean absolute d, root mean square d and R-squared. NASA score sums exp(-d/13)-1 for negative d and exp(d/10)-1 otherwise. Lower is better. Late errors grow faster.

Define positive as actual remaining life <=30. Rank by negative predicted life. AP uses recall increments as weights (stepwise PR area). The preset alert cutoff is 30. Lead is median remaining life at correctly flagged endpoints, not time since first warning. Simulator experiments reuse test labels and cannot establish an optimized operating point. Single split and seed leave sampling and training uncertainty unmeasured.
