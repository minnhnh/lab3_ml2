# Final KNN test evaluation

The saved training and test indices and the previously selected configurations were used. Each pipeline was fitted once on its complete training partition. Scaling and SVD were fitted inside that pipeline. No model setting was changed after viewing test predictions.

## Digits

- Training samples: 1437; test samples: 360.
- Test errors: 6; accuracy: 0.9833; classification error: 0.0167.
- Macro precision: 0.9836; macro recall: 0.9830; macro F1: 0.9829; balanced accuracy: 0.9830.
- Locked settings: none scaling, svd with 30 components, k = 1.

## Breast Cancer Wisconsin Diagnostic

- Training samples: 455; test samples: 114.
- Test errors: 6; accuracy: 0.9474; classification error: 0.0526.
- Macro precision: 0.9480; macro recall: 0.9385; macro F1: 0.9429; balanced accuracy: 0.9385.
- Locked settings: minmax scaling, svd with 5 components, k = 7.
