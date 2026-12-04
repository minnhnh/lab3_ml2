# KNN baseline with raw features

KNN used 5 neighbors, uniform voting, Euclidean distance, and no feature scaling. Five stratified folds were created only from the saved training rows.

## Results

- Digits reached a mean validation accuracy of 0.9875, giving a mean classification error of 0.0125.
- Breast Cancer Wisconsin Diagnostic reached a mean validation accuracy of 0.9407, giving a mean classification error of 0.0593.

## Interpretation

This is only a reference result. The value of `k` has not been tuned, and the measurements have not been scaled. The effect of the very different Breast Cancer feature ranges will be checked in the scaling experiment.

The test rows were not used for fitting, prediction, parameter selection, or reporting these scores. Each training row appears in validation data exactly once across the five saved folds.
