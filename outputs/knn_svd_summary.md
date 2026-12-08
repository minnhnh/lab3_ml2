# KNN with Truncated Singular Value Decomposition

Truncated SVD was fitted separately inside every training fold. It used the scaling choice from the earlier experiment, and k values from 1 through 31 were checked for each requested component count. Unlike PCA, Truncated SVD does not center the input matrix.

## SVD results

- Digits selected 30 components and k = 1. Mean retained variance was 95.96%. SVD produced 17 errors, compared with 18 for the full representation.
- Breast Cancer selected 5 components and k = 7. Mean retained variance was 86.97%. SVD produced 10 errors, compared with 12 for the full representation.

## Current representation comparison

- Digits errors were 18 with full features, 18 with PCA, and 17 with SVD.
- Breast Cancer errors were 12 with full features, 11 with PCA, and 10 with SVD.

Every transformation and model used training folds only. The held-out test set was not used. Final representation selection is left for the next step so the tie rules can be stated once across all three choices.
