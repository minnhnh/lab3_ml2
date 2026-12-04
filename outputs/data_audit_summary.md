# Dataset audit summary

This audit was run before splitting the data or fitting any model.

## Digits

- 1,797 samples, 64 features, and 10 classes.
- No missing values, non-finite values, duplicate feature rows, or duplicate complete rows were found.
- Class counts range from 174 to 183, so the ten classes are close to balanced.
- Feature values range from 0 to 16.
- Three border-pixel features have zero variance: pixel_0_0, pixel_4_0, pixel_4_7. They carry no distance information, but keeping them does not alter KNN distances.

## Breast Cancer Wisconsin Diagnostic

- 569 samples, 30 features, and 2 classes.
- No missing values, non-finite values, duplicate feature rows, duplicate complete rows, or zero-variance features were found.
- The malignant class has 212 samples and the benign class has 357 samples. A stratified split is required to preserve this ratio.
- Feature values range from 0 to 4254. This large difference in scale supports comparing raw KNN with scaling inside a pipeline.

## Decision for the next step

No rows need to be removed. The original datasets will be kept unchanged. The next step will create one stratified 80/20 train-test split per dataset and save the row indices so the KNN and SVM experiments use exactly the same observations.
