# Ứng dụng Demo Nhận diện Ngôn ngữ Ký hiệu Việt Nam (VSL — Nhóm 5)

Gói ứng dụng hoàn chỉnh chạy trên laptop theo đúng kế hoạch phân công trong `KE_HOACH_CAI_TIEN_VSL.md`, ghép trọn 4 mảnh ghép:

* **`capture.py`** *(Huy)*: Mở/đóng webcam, chọn camera, cung cấp khung xem trước và thu danh sách khung hình BGR gốc theo thời gian.
* **`segmenter.py`**: Bộ tự động tách từng ký hiệu theo chuyển động + khoảng dừng nghỉ (~0,9s) để nhận diện liên tục nhiều ký hiệu mà không cần ngắt thủ công.
* **`infer.py`** *(Chung)*: Đóng gói mô hình **bản 432** (`VSL_Top1.npz` + `VSL_Khoang_cach.npz` + `VSL_DIP_du_lieu.zip` dùng HOG/PCA/LDA/CNN-BiGRU, đạt **64,38% Top-1** toàn tập test và **84,93%** đúng khi hiện chữ với ngưỡng `gan_85`), cung cấp hàm `predict_clip(frames_bgr)`.
* **`sentence.py`**: Chuẩn hóa câu offline và tùy chọn hoàn thiện ngữ pháp tiếng Việt tự nhiên bằng Gemini API (khi cấu hình `GEMINI_API_KEY`).
* **`ui.py`** *(Khoa)*: Giao diện desktop Tkinter (khung webcam lật gương, nút chuyển **Tự động / Thủ công**, thanh báo chuyển động, Top-5 gợi ý đổi nhanh từ vừa thêm, ô ghép câu nhiều từ, nút Xóa từ cuối / Xóa câu / Hoàn thiện AI / **Xác nhận và đọc cả câu**).
* **`tts.py`** & **`app.py`** *(Khôi)*: Phát âm tiếng Việt theo hàng đợi (`gTTS` + `pygame`, chống đọc đúp cùng lượt, dừng sạch khi thoát) và bộ điều phối đa luồng kèm hàng đợi suy luận liên tục.

---

## 1. Cấu trúc thư mục khi chạy trên laptop

```text
vsl_app/
├── app.py                        # Điểm chạy chính của ứng dụng
├── capture.py                    # Module webcam (Huy)
├── infer.py                      # Module suy luận bản 432 (Chung)
├── ui.py                         # Giao diện desktop Tkinter (Khoa)
├── tts.py                        # Phát âm tiếng Việt theo hàng đợi (Khôi)
├── download_mediapipe_tasks.py   # Tự tải 2 tệp .task của MediaPipe
├── requirements.txt
├── test_capture.py               # Kiểm thử tự động webcam (8 ca)
├── test_project.py               # Kiểm thử tự động toàn hệ thống (7 ca)
└── models/                       # Đặt 4 tệp từ Google Drive VSL_Project vào đây
    ├── VSL_Top1.npz
    ├── VSL_Khoang_cach.npz
    ├── VSL_DIP_du_lieu.zip
    ├── label_map.json
    ├── hand_landmarker.task      # Tự tải bằng download_mediapipe_tasks.py
    └── pose_landmarker_lite.task # Tự tải bằng download_mediapipe_tasks.py
```

---

## 2. Cài đặt (Python 3.10 – 3.12)

```bash
# 1. Tạo và kích hoạt môi trường ảo (khuyến nghị)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Cài PyTorch bản CPU trước (nhẹ, không cần card rời)
pip install --index-url https://download.pytorch.org/whl/cpu torch

# 3. Cài các thư viện còn lại
pip install -r requirements.txt

# 4. Tải 2 tệp MediaPipe .task vào thư mục models/
python download_mediapipe_tasks.py
```

*(Đảm bảo đã chép `VSL_Top1.npz`, `VSL_Khoang_cach.npz`, `VSL_DIP_du_lieu.zip` và `label_map.json` từ `Google Drive / VSL_Project` vào thư mục `models/`).*

---

## 3. Lệnh chạy ứng dụng demo trên laptop

```bash
# Chạy bản đầy đủ (mặc định: Tự động nhận diện liên tục + ngưỡng gan_85)
python app.py

# Khởi động ở chế độ Thủ công (bấm Space để Bắt đầu/Kết thúc từng ký hiệu):
python app.py --manual

# Điều chỉnh thời gian dừng tay (giây) để tự ngắt ký hiệu ở chế độ Tự động:
python app.py --pause-sec 1.1

# Nếu muốn mô hình hiện chữ thường xuyên hơn (ngưỡng goc):
python app.py --mode goc

# Nếu muốn luôn hiển thị Top-5 gợi ý (không từ chối ký lại):
python app.py --mode luon_hien

# Chạy thử luồng giao diện + webcam + loa KHÔNG cần tệp trọng số:
python app.py --mock
```

*(Tùy chọn AI hoàn thiện ngữ pháp câu: đặt biến môi trường `GEMINI_API_KEY` hoặc tạo tệp `vsl_app/.env` có dòng `GEMINI_API_KEY=...` rồi bấm nút **Hoàn thiện (AI)** trên giao diện; nếu không cấu hình sẽ tự động chuẩn hóa câu offline).*

### Các lệnh kiểm thử từng module độc lập

```bash
# 1. Chạy toàn bộ 19 ca kiểm thử tự động (capture + infer + tts + ui + app + continuous/sentence)
python -m unittest -v test_capture.py test_project.py test_continuous.py

# 2. Mở màn hình thử giao diện độc lập với 3 kết quả mẫu (Khoa)
python ui.py --mock

# 3. Tự kiểm tra webcam thật + xuất ảnh đối chiếu màu sắc (Huy)
python capture.py --self-check
python capture.py --save-dir anh_nghiem_thu

# 4. Thử suy luận trực tiếp trên một file video .mp4 (Chung)
python infer.py duong_dan_video.mp4 --mode gan_85

# 5. Thử phát âm tiếng Việt "cảm ơn" qua loa laptop (Khôi)
python tts.py
```

---

## 4. Phím tắt và quy trình sử dụng khi trình diễn

1. Mở app bằng `python app.py`, kiểm tra khung webcam hiển thị đúng màu (không đảo đỏ/xanh) và trạng thái **Sẵn sàng**.
2. Nhấn **Bắt đầu** (hoặc phím `Space`), thực hiện động tác ký hiệu rõ tay trước camera.
3. Nhấn **Kết thúc** (hoặc `Space`) → app hiện **Đang nhận diện...** (độ trễ ~2–4 giây trên CPU laptop).
4. Nếu đủ tin cậy (`ok`): danh sách tối đa 5 gợi ý hiện ở cột phải → bấm chọn gợi ý mong muốn (có thể sửa chữ trong ô) → bấm **Xác nhận và đọc** để phát âm tiếng Việt qua loa (bấm đúp cùng một lượt chỉ đọc đúng 1 lần).
5. Nếu chưa đủ tin cậy (`uncertain`) hoặc mất tay (`invalid_clip`): app tự xóa lựa chọn cũ và mời bạn ký lại.
6. Nhấn **Hủy** (`Esc`) để bỏ lượt đang thu/đang nhận diện; nhấn **Ký lại** để xóa kết quả cũ; nhấn **Mở lại camera** nếu đổi thiết bị hoặc camera bị ngắt kết nối.
