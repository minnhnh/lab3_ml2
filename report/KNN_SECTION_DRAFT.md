# KNN section draft

This is the KNN part of the joint report. Table and figure numbers can be assigned after the SVM section is added. The numerical values below come from the saved experiment outputs.

## Purpose and experimental setup

The KNN experiment examined how the number of neighbors, feature scaling, and dimension reduction affected classification on two datasets with rather different inputs. Digits contains 1,797 images of handwritten digits represented by 64 pixel values. Breast Cancer Wisconsin Diagnostic contains 569 samples described by 30 numerical measurements. The former has ten classes, and the latter has two.

Both datasets used the same stratified 80/20 train and test split throughout the labwork. This left 1,437 training and 360 test samples for Digits, and 455 training and 114 test samples for Breast Cancer. Model choices came from five stratified folds of the training partition. In each fold, scaling and dimension reduction were fitted on the fold's training rows before KNN was trained. The validation rows were transformed using those fitted steps. The separate test partition was opened only after the KNN configurations had been fixed.

The initial model used five neighbors, uniform voting, Euclidean distance, and the original feature values. Values of k from 1 to 31 were then compared on the saved folds. The next experiment compared the original values with StandardScaler and MinMaxScaler. Finally, PCA and Truncated SVD were tested at several component counts. Neighbor count was selected separately for each representation because reducing the number of features can change which k works best. Pooled errors across the out of fold predictions guided the final choice.

## What changed during model selection

With the original features and k set to five, the five fold classification error was 1.25% for Digits and 5.93% for Breast Cancer. Scaling did not improve the best Digits result. Both the original values and MinMaxScaler produced 18 errors among 1,437 validation predictions, so the original values were kept for that dataset. Breast Cancer behaved differently. MinMaxScaler with k set to seven reduced the error from 5.93% for the original feature values to 2.64%, or 12 errors among 455 predictions. The feature ranges therefore mattered much more for this dataset.

PCA and SVD were compared with the full feature matrices after the scaling choice had been made. For Digits, PCA kept 30 components and gave 18 errors, the same count as the full 64 features. SVD with 30 components and k set to one gave 17 errors. For Breast Cancer, the full MinMax scaled representation gave 12 errors, PCA with five components gave 11, and SVD with five gave 10. In both datasets, the lowest observed five fold error belonged to SVD, although the gains over the closest alternative were only one validation sample. The chosen settings were therefore evaluated further rather than described as a large improvement.

| Dataset | Representation | Features or components | k | Five fold errors | Five fold error |
| --- | --- | ---: | ---: | ---: | ---: |
| Digits | Original | 64 | 5 | 18/1,437 | 1.25% |
| Digits | PCA | 30 | 1 | 18/1,437 | 1.25% |
| Digits | SVD | 30 | 1 | 17/1,437 | 1.18% |
| Breast Cancer | MinMax scaled original | 30 | 7 | 12/455 | 2.64% |
| Breast Cancer | MinMax scaled PCA | 5 | 11 | 11/455 | 2.42% |
| Breast Cancer | MinMax scaled SVD | 5 | 7 | 10/455 | 2.20% |

The [representation comparison](../outputs/figures/knn_representation_comparison.png) shows these six five fold results together. The [scaling comparison](../outputs/figures/knn_scaling_comparison.png) shows why MinMaxScaler was retained for Breast Cancer but not for Digits.

## Five fold CV, LOOCV, and the held out test

The two selected pipelines were kept fixed when leave one out cross validation was run. Digits used its original values, 30 SVD components, and one neighbor. Breast Cancer used MinMaxScaler, five SVD components, and seven neighbors. Each leave one out fit repeated the required preprocessing using only its training rows. No parameter was tuned from the LOOCV results.

The five fold and LOOCV errors were close for Digits, with 17 and 15 errors across 1,437 predictions. For Breast Cancer, LOOCV gave 13 errors rather than the 10 seen in five fold CV. The difference is modest in sample count but visible as an error rate, moving from 2.20% to 2.86%. On this machine, sequential LOOCV took 22.73 seconds for Digits and 3.54 seconds for Breast Cancer, compared with 0.12 and 0.05 seconds for five fold CV. These timings depend on the machine and implementation.

| Dataset | Five fold CV error | LOOCV error | Test error | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits | 17/1,437, 1.18% | 15/1,437, 1.04% | 6/360, 1.67% | 98.33% | 98.29% |
| Breast Cancer | 10/455, 2.20% | 13/455, 2.86% | 6/114, 5.26% | 94.74% | 94.29% |

After the CV comparison, each selected pipeline was fitted on its complete training partition and evaluated once on its held out test partition. Digits classified 354 of 360 test images correctly. Four of its six mistakes involved a true digit eight. Breast Cancer classified 108 of 114 samples correctly. Its confusion matrix shows four malignant samples predicted as benign and two benign samples predicted as malignant. The malignant recall was 38 out of 42, or 90.48%. These class level errors matter more than the overall accuracy alone when discussing this dataset.

The [CV comparison](../outputs/figures/knn_5fold_vs_loocv.png) displays both error and runtime. The [test confusion matrices](../outputs/figures/knn_final_test_confusion_matrices.png) show which classes account for the errors.

## Discussion

The test error for Digits remained near the training CV estimates, while the Breast Cancer test error reached 5.26%. Only 114 Breast Cancer samples were available for testing, so six mistakes already have a noticeable effect on the percentage. The chosen SVD model had the best five fold result among the tested representations, but that result was based on just one fewer error than PCA. It would be difficult to claim from this experiment that SVD is consistently better for new Breast Cancer data. The held out result supports a narrower conclusion. Scaling helped this dataset clearly during selection, and the final KNN pipeline still made six mistakes on its separate test partition.

For Digits, reducing 64 pixel values to 30 SVD components preserved nearly all of the observed five fold performance. The final pipeline also worked well on test data, with six errors. The change from full features to SVD improved the CV count by only one sample. That small difference should be reported alongside the result, rather than treated as strong evidence of a general advantage.

The final test predictions were not used to revise k, scaler, or component count. That separation is important here because several alternatives were explored during training. LOOCV offered another view of the fixed pipelines, but it reused the same training partition that had informed model selection. The separate test partition remains the final estimate for this particular split.
