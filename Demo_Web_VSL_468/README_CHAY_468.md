# Chạy demo VSL 468

Giải nén repo, mở thư mục `Demo_Web_VSL_468` trong VS Code và chạy `CHAY_468.bat`. Khi terminal báo `Running on http://127.0.0.1:8765`, mở địa chỉ đó trong trình duyệt.

Repo có sẵn các trọng số `.npz` và `models/VSL_DIP_du_lieu.zip` ở dạng inference-only: ZIP này chỉ gồm `weights.npz` và `selection.json`, đủ cho nhánh 432/468 lúc nhận diện. Các mảng `train.npz`, `val.npz`, `test.npz` không cần để chạy demo và không được đưa lên repo.

Lần đầu cần Internet để cài thư viện, tải hai model MediaPipe `.task` và tải thư viện Tasks Vision/WASM cho khung xương trên trình duyệt. Cần Python 3.12 x64.

Giao diện hỗ trợ webcam/video, Top‑5, chọn thời lượng 5/8/12 giây, landmark bàn tay, xác nhận đọc và lịch sử. Nếu dự đoán hiện ra, kiểm tra chữ rồi xác nhận trước khi đọc.

Mặc định, mỗi lượt ghi nhận diện một ký hiệu bằng VSL_468 và hiển thị Top-5 cho clip hợp lệ. Chế độ “Cả câu (thử nghiệm)” chỉ nạp mô hình CTC khi gửi lượt nhận diện đầu tiên trong chế độ này.
