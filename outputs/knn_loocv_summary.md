# Fixed KNN comparison between five-fold CV and LOOCV

The previously selected scaler, SVD component count, and k were kept fixed. No parameter search was performed inside either validation method. Scaler and SVD fitting occurred again inside every fold, including every leave-one-out fold.

## Digits

- Five-fold CV produced 17 errors from 1,437 predictions, with classification error 0.0118. Runtime was 0.12 seconds.
- LOOCV produced 15 errors from 1,437 predictions, with classification error 0.0104. Runtime was 22.73 seconds.
- LOOCV took 184.3 times the five-fold runtime for this sequential run.

## Breast Cancer Wisconsin Diagnostic

- Five-fold CV produced 10 errors from 455 predictions, with classification error 0.0220. Runtime was 0.05 seconds.
- LOOCV produced 13 errors from 455 predictions, with classification error 0.0286. Runtime was 3.54 seconds.
- LOOCV took 74.5 times the five-fold runtime for this sequential run.

The five-fold score is the score used during model selection, while LOOCV evaluates the locked configuration under a different resampling scheme. Neither method used the held-out test rows. Runtime values describe this machine and should be treated as experimental measurements rather than universal constants.
