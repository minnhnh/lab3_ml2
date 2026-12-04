# Shared train-test split

The split was created once with a test size of 20%, stratification by the target, and random state 42.

## Split sizes

- Digits has 1,437 training rows and 360 test rows.
- Breast Cancer Wisconsin Diagnostic has 455 training rows and 114 test rows.

## Leakage checks

- Training and test indices do not overlap.
- Every original row occurs exactly once in either training or test data.
- Every class is present in both parts of each dataset.
- No scaler, PCA, SVD, KNN, or SVM model was fitted while creating the split.
- The saved test rows must remain unused during model selection. Cross-validation will run only on the saved training rows.

The file `outputs/tables/data_split_indices.csv` is the shared source for both team members. Its `split_position` column preserves the generated row order.
