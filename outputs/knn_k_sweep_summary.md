# KNN neighbor sweep on raw features

Values from 1 through 31 were tested on the five validation folds saved during the baseline experiment. The test set was not used.

## Selected values

- Digits selected k = 5, with mean validation accuracy 0.9875 and classification error 0.0125.
- Breast Cancer Wisconsin Diagnostic selected k = 5, with mean validation accuracy 0.9407 and classification error 0.0593.

The rule selects the lowest mean cross-validation error. An exact tie is resolved with the smaller k. These values describe only the raw-feature experiment; scaling, PCA, and SVD may lead to different choices later.

The k = 5 rows reproduce the earlier baseline results exactly, confirming that both experiments used the same training observations and validation folds.
