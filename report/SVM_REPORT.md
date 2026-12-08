# Phần SVM — Nguyễn Hoàng Anh

## Mục tiêu

So sánh SVM với linear, polynomial và RBF kernel trên Digits và Breast Cancer Wisconsin Diagnostic; chọn hyperparameter bằng cross-validation; đánh giá mô hình cuối trên test set; và so sánh One-vs-One với One-vs-Rest trên Digits.

## Dữ liệu và giao thức thực nghiệm

Hai dataset được nạp trực tiếp từ `sklearn.datasets`, không tải dữ liệu ngoài:

| Dataset | Số mẫu | Số đặc trưng | Số lớp | Kích thước train/test |
|---|---:|---:|---:|---:|
| Digits | 1.797 | 64 (ảnh 8×8) | 10 | 1.437 / 360 |
| Breast Cancer Wisconsin Diagnostic | 569 | 30 | 2 | 455 / 114 |

Breast Cancer có 212 mẫu malignant và 357 benign; phép chia stratified giữ gần nguyên tỷ lệ này ở train và test. Digits có 10 lớp chữ số. Phân bố đầy đủ nằm trong `outputs/tables/svm_class_distribution.csv` và hình `outputs/figures/svm_class_distribution.png`.

Dữ liệu được chia một lần thành 80% train và 20% test bằng `stratify=y`, `random_state=42`. Trên training set, từng kernel được chọn tham số bằng 5-fold `StratifiedKFold` (shuffle, seed 42), tối ưu **macro F1**. `StandardScaler` đặt trong `Pipeline`, nên mỗi fold chỉ fit scaler trên fold training tương ứng. Test set không được dùng để chọn tham số. Sau khi chốt tham số, mô hình được refit trên toàn bộ training set và đánh giá một lần trên test set.

Lưới tham số:

- Linear: `C ∈ {0.01, 0.1, 1, 10, 100}`.
- Polynomial: `C ∈ {0.1, 1, 10}`, `gamma ∈ {scale, 0.001, 0.01, 0.1}`, `degree ∈ {2, 3, 4}`.
- RBF: `C ∈ {0.1, 1, 10, 100}`, `gamma ∈ {scale, 0.001, 0.01, 0.1, 1}`.

Macro F1 được dùng để chọn mô hình nhằm cho mỗi lớp trọng số ngang nhau. Báo cáo test gồm accuracy, classification error, macro precision, macro recall, macro F1, balanced accuracy và confusion matrix. Toàn bộ điểm CV của các cấu hình đã thử được lưu ở `outputs/tables/svm_cv_grid_results.csv`.

## Phân tích và trực quan hóa

Biểu đồ PCA được tạo sau khi standardize dữ liệu. Scaler và PCA chỉ được fit trên training split; test points được chiếu bằng cùng phép biến đổi đã fit. Hai thành phần đầu giải thích 21,7% phương sai của Digits và 63,4% của Breast Cancer. Trong hình, các chữ số chồng lấn mạnh ở phép chiếu 2D; hai lớp Breast Cancer có xu hướng tách nhau rõ hơn nhưng vẫn có vùng giao nhau.

PCA hai chiều làm mất phần lớn thông tin của Digits nên chỉ hỗ trợ quan sát, không chứng minh dữ liệu không thể phân tách tuyến tính trong 64 chiều ban đầu. Kết quả linear SVM trên toàn bộ feature cho thấy một ranh giới tuyến tính vẫn phân loại tốt cả hai dataset.

![PCA projection của hai dataset](../outputs/figures/svm_pca_projections.png)

## Chọn kernel và tham số

| Dataset | Kernel | Tham số được chọn | CV macro F1 |
|---|---|---|---:|
| Digits | Linear | `C=0.1` | 0.9797 |
| Digits | Polynomial | `C=0.1, degree=3, gamma=0.1` | **0.9833** |
| Digits | RBF | `C=1, gamma=scale` | 0.9812 |
| Breast Cancer | Linear | `C=0.1` | 0.9739 |
| Breast Cancer | Polynomial | `C=1, degree=3, gamma=0.1` | 0.9590 |
| Breast Cancer | RBF | `C=10, gamma=0.01` | **0.9739** |

Với Digits, cấu hình polynomial có macro F1 CV cao nhất; chênh lệch so với RBF là nhỏ (khoảng 0,0021), nên chưa thể xem đây là ưu thế lớn. Với Breast Cancer, RBF và linear gần như ngang nhau (0.973888 và 0.973853), trong khi polynomial thấp hơn. Vì vậy việc tăng độ phức tạp phi tuyến không đem lại lợi ích nhất quán cho cả hai dataset.

Grid search đánh giá các giá trị `C` trên mỗi kernel, `gamma` trên polynomial/RBF và `degree` trên polynomial. Ngoài bảng điểm của từng cấu hình, `svm_hyperparameter_sensitivity.csv` tổng hợp macro F1 CV trung bình theo từng giá trị tham số, lấy trung bình qua các giá trị tham số còn lại; hình tương ứng trực quan hóa các xu hướng biên. Đây là phân tích ảnh hưởng trong phạm vi grid đã thử, không phải kiểm tra mọi giá trị liên tục có thể có. Các giá trị tối ưu chỉ được chọn từ CV trên training set.

Xu hướng trong grid cho thấy linear SVM đạt điểm CV cao nhất quanh `C=0.1` ở cả hai dataset; với Breast Cancer, điểm trung bình giảm khi `C` quá lớn (`C=100`). Polynomial nhạy với `gamma`: `gamma=0.1` cho macro F1 CV trung bình cao nhất trong grid polynomial, còn `gamma=0.001` cho điểm thấp. RBF trên Breast Cancer cao nhất quanh `gamma=0.01`; Digits có kết quả tương tự giữa `gamma=scale` và `0.01`, trong khi `gamma=1` kém rõ rệt. Ảnh hưởng của degree phụ thuộc dataset: trung bình biên của Digits cao hơn ở degree 2, còn Breast Cancer cao hơn ở degree 3.

Điểm trung bình biên không thay thế kết quả chọn tổ hợp: các tham số tương tác với nhau. Ví dụ, polynomial Digits đạt tổ hợp tốt nhất tại `C=0.1, degree=3, gamma=0.1`, dù trung bình biên của `C` cao nhất tại `C=10` khi lấy trung bình trên mọi degree và gamma. Vì vậy bảng chọn mô hình ở trên dùng CV macro F1 của **từng tổ hợp đầy đủ**.

![Ảnh hưởng biên của hyperparameter trên training CV](../outputs/figures/svm_hyperparameter_sensitivity.png)

## Kết quả trên test set

| Dataset | Kernel đã tune | Accuracy | Error | Macro precision | Macro recall | Macro F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| Digits | Linear | 0.9833 | 0.0167 | 0.9834 | 0.9831 | 0.9831 | 0.9831 |
| Digits | Polynomial | **0.9944** | **0.0056** | **0.9945** | **0.9944** | **0.9944** | **0.9944** |
| Digits | RBF | 0.9750 | 0.0250 | 0.9760 | 0.9748 | 0.9748 | 0.9748 |
| Breast Cancer | Linear | 0.9825 | 0.0175 | 0.9812 | 0.9812 | 0.9812 | 0.9812 |
| Breast Cancer | Polynomial | 0.9825 | 0.0175 | 0.9865 | 0.9762 | 0.9810 | 0.9762 |
| Breast Cancer | RBF | 0.9825 | 0.0175 | 0.9812 | 0.9812 | 0.9812 | 0.9812 |

Trên Digits, polynomial đạt tốt nhất với 358/360 dự đoán đúng. Linear đúng 354/360 và RBF đúng 351/360. Trên Breast Cancer, cả ba kernel đều đúng 112/114 mẫu. Polynomial có macro precision cao hơn nhưng recall thấp hơn vì bỏ sót 2 mẫu malignant trong 42 mẫu malignant; linear và RBF nhận đúng 41/42 malignant và 71/72 benign. Với lớp malignant, recall cần được quan sát riêng nếu mục tiêu là hạn chế ca bệnh bị bỏ sót.

![So sánh macro F1 của CV và test](../outputs/figures/svm_kernel_comparison.png)

Confusion matrices của từng cấu hình nằm tại `outputs/figures/svm_confusion_*.png`. Bảng metrics và classification report theo từng lớp được lưu ở `outputs/tables/svm_test_metrics.csv` và `outputs/tables/svm_classification_report.csv`.

## Multi-class: One-vs-One và One-vs-Rest

SVC trong scikit-learn hỗ trợ multi-class bằng One-vs-One mặc định. OvO xây dựng một classifier cho mỗi cặp lớp; 10 lớp Digits tạo 45 cặp. OvR xây dựng 10 classifier, mỗi classifier phân biệt một chữ số với chín chữ số còn lại. Để so sánh chiến lược công bằng, cả hai dùng cùng polynomial SVC (`C=0.1`, `degree=3`, `gamma=0.1`), cấu hình polynomial được chọn tốt nhất bằng CV trên training set.

| Chiến lược | Accuracy | Classification error | Macro precision | Macro recall | Macro F1 | Balanced accuracy | Fit (s) | Predict (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OvO | **0.9917** | **0.0083** | **0.9921** | **0.9917** | **0.9917** | **0.9917** | 0.162 | 0.150 |
| OvR | 0.9861 | 0.0139 | 0.9862 | 0.9860 | 0.9860 | 0.9860 | 0.334 | 0.053 |

Trong lần chạy này, OvO đúng 357/360 mẫu và OvR đúng 355/360. OvO có điểm số cao hơn trên split này và fit nhanh hơn, còn OvR predict nhanh hơn. Thời gian phụ thuộc máy và tải hệ thống, vì vậy nên xem thời gian là quan sát của lần chạy hiện tại, không phải kết luận phổ quát về tốc độ. Điểm test của OvO/OvR thấp hơn đôi chút so với mô hình polynomial SVC đa lớp ở bảng trên; cách bao bọc classifier làm chiến lược huấn luyện khác đi dù base SVC và tham số giống nhau.

## Kết luận

- Với Digits, polynomial là lựa chọn tốt nhất trong grid đã thử: CV macro F1 0.9833 và test accuracy 0.9944. RBF không vượt linear trên test set ở cấu hình được chọn.
- Với Breast Cancer, linear và RBF có hiệu năng tương đương; cả ba kernel đạt test accuracy 0.9825. Polynomial không cải thiện accuracy và có recall malignant thấp hơn.
- PCA 2D cho thấy Breast Cancer dễ quan sát thành hai cụm hơn Digits, nhưng mô hình được đánh giá trong toàn bộ không gian feature, không phải chỉ trong hình PCA.
- Trên Digits, OvO nhỉnh hơn OvR về các metric test trong lần chia này; OvR dự đoán nhanh hơn trong lần đo này. Cần diễn giải thận trọng vì chỉ dùng một holdout split.
- Hạn chế chính là một phép chia test duy nhất và việc tham số chỉ được tìm trong các grid đã định trước. CV được dùng cho chọn tham số, còn kết quả test bên trên là ước lượng cuối trên holdout chưa dùng để tuning.

## Tệp đầu ra và cách tái tạo

- Notebook: `notebooks/svm_classification.ipynb`
- Mã pipeline: `src/svm_analysis.py`
- Bảng: `outputs/tables/svm_*.csv`
- Hình: `outputs/figures/svm_*.png`

Từ thư mục gốc repo, chạy:

```bash
python src/svm_analysis.py
```

Hoặc mở notebook bằng JupyterLab và chạy toàn bộ cell từ đầu. Cả hai cách đều tạo lại các bảng và hình bằng cùng seed, split và quy trình CV.
