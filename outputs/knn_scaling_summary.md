# KNN scaling comparison

No scaling, StandardScaler, and MinMaxScaler were compared. Each scaler was placed inside the KNN pipeline and fitted again within every training fold. Values of k from 1 through 31 were tuned separately for each option.

## Main results

- Digits selected no scaling with k = 5. The selected raw model made 18 errors in 1,437 out-of-fold predictions. MinMax also made 18 errors, so scaling did not improve the pooled result and the simpler raw pipeline was retained.
- Breast Cancer Wisconsin Diagnostic selected MinMaxScaler with k = 7. It made 12 errors in 455 out-of-fold predictions, giving pooled accuracy 0.9736 and pooled classification error 0.0264.
- The unscaled Breast Cancer result had accuracy 0.9407 and error 0.0593, which provides the direct baseline for judging the selected scaler.

Selection used the pooled out-of-fold error because the Digits folds differ in size by one sample. Exact ties prefer the simpler scaling choice, followed by the smaller k. The no-scaling rows reproduce the earlier k sweep exactly. The held-out test set was not used. These selections may change again when PCA and SVD are introduced.
