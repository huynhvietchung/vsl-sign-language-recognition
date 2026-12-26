# Chạy demo VSL 468

Giải nén gói, mở thư mục trong VS Code và chạy `CHAY_468.bat`. Khi terminal báo
`Running on http://127.0.0.1:8765`, mở địa chỉ đó trong trình duyệt.

Trang có chọn camera, mở lại camera, khung hướng dẫn và landmark bàn tay trực tiếp,
Top‑5 kèm thanh tin cậy, thời lượng ghi 5/8/12 giây, nút ghi lại, sửa nội dung,
xác nhận đọc, sao chép và lịch sử phân biệt dự đoán với chữ đã xác nhận. Có thể
chọn một video chứa một ký hiệu để thử thay cho webcam.

Lần đầu cần Internet để cài thư viện và tải model MediaPipe. Phần vẽ landmark
trên trình duyệt tải thư viện Tasks Vision/WASM từ jsDelivr/MediaPipe; video
không được gửi tới dịch vụ MediaPipe. Cần cài Python 3.12 x64. Các model VSL
432 và checkpoint 468 đã nằm trong thư mục `models`.

Khi giao diện hiện dự đoán, bấm gợi ý để đưa chữ vào ô sửa. Chỉnh chữ nếu cần,
rồi bấm **Xác nhận và đọc**. Trình duyệt cần có giọng tiếng Việt để đọc thành
tiếng. Nếu vùng landmark báo chưa tải được, kiểm tra Internet rồi bấm **Mở lại
camera**.
