# KNN with Principal Component Analysis

PCA was fitted separately inside every training fold. Digits used its previously selected raw representation, while Breast Cancer used MinMaxScaler before PCA. For each requested component count, k values from 1 through 31 were evaluated on the stored folds.

## Results

- Digits selected 30 components and k = 1. The retained variance averaged 95.97%. PCA produced 18 out-of-fold errors, compared with 18 for all 64 features.
- Breast Cancer selected 5 components and k = 11. The retained variance averaged 88.16%. PCA produced 11 out-of-fold errors, compared with 12 for all 30 features.

The component and neighbor choices used only training-fold results. The held-out test set was not used. SVD will be evaluated separately before choosing the final representation.
