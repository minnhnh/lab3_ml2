# Locked KNN configurations

The final KNN settings were selected from the full-feature, PCA, and SVD candidates by pooled out-of-fold error. Exact ties would prefer fewer dimensions, then the simpler representation, and then the smaller k. The held-out test set was not involved.

## Digits

The locked pipeline uses no scaling, SVD with 30 components, and k = 1. It produced 17 errors in 1,437 training-fold predictions. The full and PCA candidates each produced 18 and 18 errors.

## Breast Cancer Wisconsin Diagnostic

The locked pipeline uses MinMaxScaler, SVD with 5 components, and k = 7. It produced 10 errors in 455 training-fold predictions. The full and PCA candidates produced 12 and 11 errors.

These settings are now fixed. LOOCV will evaluate these exact pipelines without tuning k, scaling, reduction method, or component count again.
