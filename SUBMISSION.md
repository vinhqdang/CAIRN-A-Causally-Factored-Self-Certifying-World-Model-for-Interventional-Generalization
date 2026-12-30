# Ghi chú nộp bài CAIRN

- **Tạp chí:** Neural Networks (Elsevier), https://www.editorialmanager.com/neunet/
- **Ngày nộp:** 2026-12-30 (giờ UTC)
- **Trạng thái:** đã nộp, chờ mã bản thảo
- **Mã bản thảo:** (điền khi có email xác nhận)
- **Tựa:** CAIRN: Learning fault hypotheses from neural world models for sequential diagnosis and repair
- **Tác giả:** Quang-Vinh Dang, British University Vietnam (vinh.dq4@buv.edu.vn)
- **Section dự định chọn:** Learning Systems
- **Classifications đã gợi ý:** 250 Deep neural networks; 20 Bayesian graphic models; 120 Neural network applications (sửa lại nếu đã chọn khác)
- **Keywords:** fault diagnosis; neural world models; e-processes; conformal calibration; distribution shift; model repair
- **Bản nộp:** 86 trang, có khai báo dùng AI, ứng với commit `3ca8f96` trên `main`

## Mã kiểm tra của bộ file cuối (SHA-256)

```
2b2e22783c1d63cd160d19527d2d9dcb322fda0751557af7062f82ec3892f3ee  cover_letter.docx
0c92b6e064c4abe7df8f1e831b5f5aaafbe114a9d3c334b43bed98b2a3bd6a22  cover_letter.pdf
ff622743c211abf3add4024ae97652ba88dde6c62fcf4aee457b53b87ee890f9  highlights.docx
6516ec45a2755994b15ce5e136a4778c2d42ca60c6922256c38431a42877b73a  highlights.pdf
52f38692e78cbbbb10877588ac96d9a87fdb6908652738dc52ccafaa3d1de826  latex_source.zip
7ad042652267f64c0d4f216a76ae959a7c099dd3db25d16d5c83ff63ac4cff00  manuscript.pdf
```

## Khi có phản biện, nhớ các điểm yếu đã biết

- Gộp cả 40 so sánh của vòng lặp vào một họ Holm thì không cái nào đạt 0.05 (nhỏ nhất 0.078).
- Trên HalfCheetah, bet theo đầu vào không giúp thêm. Kết quả hầm gió chỉ mang tính thăm dò.
- Benchmark tương tác bậc cao do mình dựng riêng, chỉ đo phát hiện lỗi. Baseline bậc bốn thêm sau.
- CUSUM nhanh hơn khi trung bình lệch rõ và phục vụ vòng lặp tốt hơn trên motor.
- Recursive least squares dự đoán ngang khi hiệu ứng cộng tính.
- Cạnh bị thiếu trong đồ thị học được thì không gọi tên được.
