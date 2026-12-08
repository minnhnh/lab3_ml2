# Labwork 3 - Classification I

Nhóm gồm:

- Nguyễn Hoàng Minh - 2410601
- Nguyễn Hoàng Anh - 2410064

Lab này mình làm hai phần là KNN và SVM. Hai dataset chốt dùng chung cho cả hai phần để kết quả dễ so sánh và đỡ phải xử lý lại dữ liệu nhiều lần.

## Dataset đã chọn

### Digits

- 1.797 mẫu ảnh chữ số từ 0 đến 9
- 64 đặc trưng, tương ứng với ảnh 8 x 8 pixel
- 10 lớp
- Dùng làm dataset multi-class, đồng thời phù hợp để thử PCA, SVD, OvO và OvR

### Breast Cancer Wisconsin Diagnostic

- 569 mẫu
- 30 đặc trưng
- 2 lớp benign và malignant
- Dùng cho bài toán binary classification và kiểm tra ảnh hưởng của feature scaling

Cả hai dataset đều lấy trực tiếp từ `sklearn.datasets`, không cần tải file dữ liệu ngoài.

## Những phần bắt buộc phải làm

### KNN

1. Giới thiệu hai dataset.
2. Chạy KNN và tính classification error trên test set.
3. Thử nhiều giá trị `k` rồi phân tích kết quả.
4. So sánh trước và sau khi scale dữ liệu.
5. Chạy PCA và SVD, sau đó so sánh với dữ liệu gốc.
6. Dùng K-fold cross-validation để chọn `k`.
7. Chạy LOOCV và so sánh với K-fold.

### SVM

1. Phân tích và trực quan hóa dữ liệu.
2. Nhận xét các lớp có dễ phân tách tuyến tính hay không.
3. So sánh linear, polynomial và RBF kernel.
4. Kiểm tra ảnh hưởng của `C`, `gamma` và `degree`, sau đó chọn tham số bằng cross-validation.
5. Đánh giá bằng accuracy, classification error, precision, recall, macro F1, balanced accuracy và confusion matrix.
6. Giải thích rồi thực nghiệm One-vs-One và One-vs-Rest trên Digits.

## Quy ước chung để không bị data leakage

- Chia train và test ngay từ đầu theo tỷ lệ 80/20, có `stratify=y` và `random_state=42`.
- Test set chỉ dùng ở lần đánh giá cuối, không dùng để chọn mô hình.
- Không scale toàn bộ dữ liệu trước khi chia.
- StandardScaler, PCA và SVD phải nằm trong `Pipeline` để được fit lại trong từng fold.
- `k`, kernel, số chiều, `C`, `gamma` và `degree` đều phải được chọn bằng training data hoặc cross-validation.
- Hai phần KNN và SVM dùng chung một cách chia dữ liệu để kết quả còn so sánh được.

## Chia việc

### Nguyễn Hoàng Minh

Minh làm phần KNN trên cả Digits và Breast Cancer.

- Chuẩn bị hàm load dữ liệu và chia train/test dùng chung cho cả nhóm.
- Kiểm tra missing values, duplicate và phân bố lớp cơ bản.
- Chạy KNN baseline.
- Thử `k` từ 1 đến 31.
- So sánh không scale, StandardScaler và MinMaxScaler.
- Làm phần PCA và SVD.
- Dùng 5-fold CV để chọn `k`.
- Chạy LOOCV với cấu hình đã chọn, không chạy tuning lồng bên trong LOOCV.
- Lưu bảng kết quả và hình của phần KNN.
- Viết phần phương pháp và kết quả KNN vào report.

### Nguyễn Hoàng Anh

Hoàng Anh làm phần SVM trên cả Digits và Breast Cancer.

- Phân tích và trực quan hóa phân bố dữ liệu.
- Dùng PCA hai chiều để hỗ trợ nhận xét về khả năng phân tách lớp.
- Chạy SVM với linear, polynomial và RBF kernel.
- Tune `C`, `gamma` và `degree` bằng cross-validation trên training set.
- Tổng hợp accuracy, classification error, macro F1, balanced accuracy và confusion matrix.
- Chạy One-vs-One và One-vs-Rest trên Digits.
- So sánh kết quả và thời gian chạy của OvO với OvR.
- Lưu bảng kết quả và hình của phần SVM.
- Viết phần phương pháp và kết quả SVM vào report.

### Phần làm chung

- Thống nhất tên cột và định dạng file kết quả trước khi bắt đầu.
- Không tự chia lại dataset bằng random seed khác.
- Khi ghép bài phải restart kernel và chạy lại toàn bộ notebook từ đầu.
- Cùng kiểm tra số liệu trong notebook, bảng, hình và report có khớp nhau không.
- Báo cáo cuối do một người ghép để tránh hai phần có cách trình bày khác hẳn nhau.

## Tiến độ 7 ngày

- Ngày 1 - Chuẩn bị dữ liệu, chia train/test và tạo pipeline chung.
- Ngày 2 - KNN baseline, thử `k`, scaling và trực quan hóa dữ liệu cho SVM.
- Ngày 3 - PCA, SVD, K-fold, LOOCV và bắt đầu so sánh SVM kernel.
- Ngày 4 - Hoàn thiện KNN, tune tham số SVM.
- Ngày 5 - OvO, OvR, confusion matrix và chốt các bảng kết quả.
- Ngày 6 - Ghép nội dung report.
- Ngày 7 - Chạy lại code, kiểm tra data leakage, sửa report và xuất PDF.

## Cấu trúc repository

```text
lab3_ml2/
├── docs/                # Đề bài và phần ghi chú yêu cầu
├── notebooks/           # Notebook KNN và SVM
├── src/                 # Hàm dùng chung nếu cần tách khỏi notebook
├── outputs/
│   ├── figures/         # Hình dùng trong report
│   └── tables/          # Bảng kết quả CSV
├── report/              # Bản Word và PDF cuối
├── requirements.txt
└── README.md
```

## Phần SVM đã hoàn thành

Phần của Nguyễn Hoàng Anh được triển khai trong [`notebooks/svm_classification.ipynb`](notebooks/svm_classification.ipynb), với pipeline có thể chạy lại tại [`src/svm_analysis.py`](src/svm_analysis.py). Kết quả, hình và phần nội dung báo cáo tiếng Việt nằm trong `outputs/` và [`report/SVM_REPORT.md`](report/SVM_REPORT.md).

Từ thư mục gốc repo, cài thư viện trong môi trường Python rồi chạy:

```bash
python src/svm_analysis.py
```

Pipeline dùng chung train/test split 80/20, seed 42 và stratified 5-fold CV; scaler được fit bên trong pipeline của từng fold để tránh data leakage. Dữ liệu lấy trực tiếp từ scikit-learn.

## Phần KNN của Nguyễn Hoàng Minh

Các thí nghiệm KNN nằm trong `src/run_knn_*.py` và `src/select_knn_final_config.py`. Phần viết để ghép báo cáo nằm ở [`report/KNN_SECTION_DRAFT.md`](report/KNN_SECTION_DRAFT.md). Bảng kết quả và hình đã lưu trong `outputs/tables/` và `outputs/figures/`.

KNN dùng chỉ số train/test đã lưu ở `outputs/tables/data_split_indices.csv`. Sau khi chọn k, cách scale và số chiều bằng 5-fold CV trên train, cấu hình được khóa tại `outputs/knn_final_config.json`. LOOCV chạy trên cấu hình này; test chỉ dùng cho lần đánh giá cuối.

Chạy lại từng bước từ thư mục gốc repo bằng `python -m src.run_knn_scaling`, `python -m src.run_knn_pca`, `python -m src.run_knn_svd`, `python -m src.select_knn_final_config`, `python -m src.run_knn_loocv`, rồi `python -m src.run_knn_final_test`.
