# Nội dung đề Classification I

File gốc có hai phần, gồm 7 yêu cầu KNN và 6 yêu cầu SVM.

## KNN Classification

Mục đích của phần này là xem lựa chọn tham số, preprocessing và dimensionality reduction ảnh hưởng đến KNN như thế nào.

1. Chọn hai dataset công khai có nhãn và mô tả đặc điểm của chúng.
2. Chạy KNN trên cả hai dataset, trình bày experimental protocol và tính classification error trên test data.
3. Thử nhiều giá trị `k`, sau đó phân tích và so sánh kết quả.
4. Áp dụng normalization hoặc standardization rồi giải thích việc scaling có cải thiện kết quả hay không.
5. Dùng cả PCA và SVD để giảm chiều, chạy lại KNN và so sánh với dữ liệu gốc.
6. Dùng K-fold cross-validation để chọn `k` phù hợp rồi đánh giá mô hình.
7. Chạy LOOCV, tính classification error và so sánh với K-fold.

## SVM Classification

Mục đích của phần này là nghiên cứu SVM bằng scikit-learn.

1. Chọn hai dataset công khai có nhãn, trong đó ít nhất một dataset là multi-class.
2. Phân tích và trực quan hóa phân bố dữ liệu, sau đó nhận xét khả năng phân tách tuyến tính.
3. Chạy SVM với nhiều kernel như linear, polynomial và RBF rồi so sánh kết quả.
4. Kiểm tra ảnh hưởng của các hyperparameter như `C` và `gamma`, dùng cross-validation để chọn tham số.
5. Đánh giá bằng các metric phù hợp và thảo luận kết quả.
6. Giải thích cách SVM xử lý multi-class, mô tả OvO và OvR rồi thực nghiệm trên dataset multi-class.

## Những phần đề không quy định sẵn

- Dataset cụ thể
- Tỷ lệ train/test
- Phạm vi `k`
- Số fold
- Ngưỡng phương sai hoặc số thành phần PCA và SVD
- Grid của `C`, `gamma` và `degree`
- Metric chính để chọn SVM
- Định dạng nộp bài

Nhóm sẽ dùng Digits và Breast Cancer, chia train/test 80/20 và dùng 5-fold stratified cross-validation. Đây là lựa chọn của nhóm chứ không phải thông số bắt buộc trong đề.
