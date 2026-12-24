"""Module thu ký hiệu từ webcam cho dự án VSL (Phần việc của Huy).

Quy ước bàn giao:
- Mở/đóng webcam bằng OpenCV, hỗ trợ chọn lại thiết bị khi laptop có nhiều camera.
- Chỉ báo sẵn sàng (CaptureState.READY) sau khi mở được camera và đọc thành công khung hình đầu tiên.
- Dùng một vòng đọc camera nền duy nhất cho cả xem trước (preview) và thu lượt ký.
- Khi kết thúc lượt thu, trả về danh sách các khung hình BGR gốc (``uint8``, kích thước ``(H, W, 3)``)
  theo đúng thứ tự thời gian, không vẽ chữ, không lật gương và không đổi hệ màu.
- Nếu cần lật gương hoặc đổi sang RGB cho giao diện, chỉ áp dụng trên bản xem trước qua
  :func:`to_preview_frame` hoặc ``get_preview_frame(to_rgb=..., mirror=...)``.
- Phần lấy mẫu 32 khung hình và trích xuất đặc trưng MediaPipe thuộc module của Chung (``infer.py``).
"""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Optional, Union

import cv2
import numpy as np

CameraSource = Union[int, str]


class CaptureState(str, Enum):
    """Trạng thái hoạt động của webcam."""

    CLOSED = "closed"
    READY = "ready"
    RECORDING = "recording"
    ERROR = "error"


class CameraError(RuntimeError):
    """Lỗi kỹ thuật liên quan đến thiết bị webcam."""

    def __init__(self, message: str, *, code: str = "camera_error") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class CameraBusyError(CameraError):
    """Không mở được camera (đang bận, chưa cấp quyền hoặc không tồn tại)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="camera_busy")


class CameraDisconnectedError(CameraError):
    """Camera bị mất kết nối giữa chừng khi đang xem trước hoặc đang thu."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="camera_disconnected")


class EmptyClipError(ValueError):
    """Lượt thu kết thúc khi chưa ghi nhận được khung hình nào."""


def _is_valid_bgr_frame(frame: object) -> bool:
    """Kiểm tra frame có phải mảng BGR uint8 hợp lệ kích thước (H, W, 3)."""
    return (
        isinstance(frame, np.ndarray)
        and frame.dtype == np.uint8
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.shape[0] > 0
        and frame.shape[1] > 0
    )


def to_preview_frame(
    frame_bgr: np.ndarray,
    *,
    to_rgb: bool = True,
    mirror: bool = True,
) -> np.ndarray:
    """Tạo bản sao khung hình phục vụ hiển thị giao diện.

    Hàm không làm thay đổi mảng BGR gốc. Dùng ``to_rgb=True`` cho Tkinter/PIL/PyQt
    và ``to_rgb=False`` nếu hiển thị trực tiếp bằng ``cv2.imshow``.
    """
    if not _is_valid_bgr_frame(frame_bgr):
        raise ValueError("Khung hình đầu vào phải là mảng BGR uint8 có dạng (H, W, 3).")

    preview = frame_bgr
    if mirror:
        preview = cv2.flip(preview, 1)
    if to_rgb:
        preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    if preview is frame_bgr:
        return frame_bgr.copy()
    return np.ascontiguousarray(preview)


def analyze_frame_quality(frame_bgr: np.ndarray) -> tuple[str, float, str]:
    """Đánh giá nhanh chất lượng ánh sáng/tương phản trên lưới lấy mẫu thưa (<0.05ms).

    Returns:
        Bộ ``(ma_trang_thai, do_sang_tb, canh_bao_tieng_viet)``.
        ``ma_trang_thai`` thuộc ``("ok", "too_dark", "too_bright", "low_contrast")``.
    """
    if not _is_valid_bgr_frame(frame_bgr):
        return ("ok", 128.0, "")
    sub = frame_bgr[::8, ::8].astype(np.float32)
    luma = 0.114 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.299 * sub[:, :, 2]
    mean_val = float(luma.mean())
    std_val = float(luma.std())
    if mean_val < 45.0:
        return ("too_dark", mean_val, "Thiếu sáng — hãy bật thêm đèn hoặc hướng về phía sáng")
    if mean_val > 232.0:
        return ("too_bright", mean_val, "Ngược sáng / quá chói — tránh quay thẳng vào đèn hoặc cửa sổ")
    if std_val < 15.0:
        return ("low_contrast", mean_val, "Độ tương phản thấp — kiểm tra ống kính camera")
    return ("ok", mean_val, "")


def _open_video_capture(source: CameraSource) -> cv2.VideoCapture:
    """Mở nguồn video bằng OpenCV, ưu tiên DirectShow trên Windows để giảm trễ mở & trễ buffer."""
    if (
        sys.platform == "win32"
        and isinstance(source, int)
        and hasattr(cv2, "CAP_DSHOW")
    ):
        try:
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        except TypeError:
            # Tương thích các hàm giả lập VideoCapture chỉ nhận 1 tham số trong kiểm thử
            return cv2.VideoCapture(source)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(source)


def list_cameras(max_index: int = 5) -> list[int]:
    """Dò danh sách chỉ số camera mở được và đọc được khung hình đầu tiên."""
    available: list[int] = []
    for idx in range(max_index):
        cap = _open_video_capture(idx)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and _is_valid_bgr_frame(frame):
                    available.append(idx)
        finally:
            cap.release()
    return available


class WebcamCapture:
    """Quản lý vòng đời webcam, cung cấp khung xem trước và thu một lượt ký.

    Có thể dùng theo hai cách:
    1. Polling từ giao diện: gọi ``get_preview_frame(...)`` định kỳ theo timer UI.
    2. Callback: truyền ``on_frame``, ``on_error``, ``on_state_change`` khi khởi tạo.
    """

    def __init__(
        self,
        camera_index: CameraSource = 0,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
        low_latency: bool = True,
        prefer_mjpg: bool = False,
        max_frames: Optional[int] = 600,
        max_consecutive_failures: int = 3,
        read_interval_s: float = 0.001,
        on_frame: Optional[Callable[[np.ndarray], None]] = None,
        on_error: Optional[Callable[[CameraError], None]] = None,
        on_state_change: Optional[Callable[[CaptureState], None]] = None,
    ) -> None:
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames phải >= 1 hoặc None.")
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures phải >= 1.")

        self._camera_index: CameraSource = camera_index
        self._width = width
        self._height = height
        self._fps = fps
        self._low_latency = bool(low_latency)
        self._prefer_mjpg = bool(prefer_mjpg)
        self._max_frames = max_frames
        self._max_consecutive_failures = max_consecutive_failures
        self._read_interval_s = read_interval_s

        self._on_frame = on_frame
        self._on_error = on_error
        self._on_state_change = on_state_change

        self._lock = threading.RLock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._state = CaptureState.CLOSED
        self._recording = False
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._measured_fps: float = 0.0
        self._quality_info: tuple[str, float, str] = ("ok", 128.0, "")
        self._recorded_frames: list[np.ndarray] = []
        self._last_error: Optional[CameraError] = None

    @property
    def camera_index(self) -> CameraSource:
        with self._lock:
            return self._camera_index

    @property
    def state(self) -> CaptureState:
        with self._lock:
            return self._state

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._state in (CaptureState.READY, CaptureState.RECORDING)

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._state == CaptureState.READY

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording and self._state == CaptureState.RECORDING

    @property
    def recorded_frame_count(self) -> int:
        with self._lock:
            return len(self._recorded_frames)

    @property
    def last_error(self) -> Optional[CameraError]:
        with self._lock:
            return self._last_error

    @property
    def frame_id(self) -> int:
        with self._lock:
            return self._frame_id

    @property
    def measured_fps(self) -> float:
        with self._lock:
            return self._measured_fps

    @property
    def quality_info(self) -> tuple[str, float, str]:
        with self._lock:
            return self._quality_info

    def _emit_state(self, new_state: CaptureState) -> None:
        callback = self._on_state_change
        if callback is not None:
            callback(new_state)

    def _emit_error(self, err: CameraError) -> None:
        callback = self._on_error
        if callback is not None:
            callback(err)

    def open(self, camera_index: Optional[CameraSource] = None) -> None:
        """Mở webcam và xác nhận đọc được khung hình đầu tiên trước khi báo Sẵn sàng."""
        self.close()

        target_index = self._camera_index if camera_index is None else camera_index
        cap = _open_video_capture(target_index)

        if not cap.isOpened():
            cap.release()
            err = CameraBusyError(
                f"Không mở được camera {target_index}. "
                "Kiểm tra xem camera có đang bận ở ứng dụng khác hoặc chưa được cấp quyền không."
            )
            with self._lock:
                self._camera_index = target_index
                self._last_error = err
                self._state = CaptureState.ERROR
            self._emit_state(CaptureState.ERROR)
            self._emit_error(err)
            raise err

        if self._low_latency and hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self._prefer_mjpg and hasattr(cv2, "CAP_PROP_FOURCC") and hasattr(cv2, "VideoWriter_fourcc"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if self._width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        if self._height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        if self._fps is not None:
            cap.set(cv2.CAP_PROP_FPS, self._fps)

        ok, first_frame = cap.read()
        if not ok or not _is_valid_bgr_frame(first_frame):
            cap.release()
            err = CameraError(
                f"Camera {target_index} đã mở nhưng không đọc được khung hình đầu tiên.",
                code="first_frame_failed",
            )
            with self._lock:
                self._camera_index = target_index
                self._last_error = err
                self._state = CaptureState.ERROR
            self._emit_state(CaptureState.ERROR)
            self._emit_error(err)
            raise err

        first_copy = first_frame.copy()
        first_quality = analyze_frame_quality(first_copy)
        with self._lock:
            self._camera_index = target_index
            self._cap = cap
            self._latest_frame = first_copy
            self._frame_id += 1
            self._measured_fps = 0.0
            self._quality_info = first_quality
            self._recorded_frames = []
            self._recording = False
            self._last_error = None
            self._state = CaptureState.READY
            self._stop_event.clear()

            thread = threading.Thread(
                target=self._read_loop,
                args=(cap,),
                name=f"vsl-webcam-{target_index}",
                daemon=True,
            )
            self._thread = thread

        self._emit_state(CaptureState.READY)
        if self._on_frame is not None:
            self._on_frame(first_copy)
        thread.start()

    def select_camera(self, camera_index: CameraSource) -> None:
        """Chuyển sang thiết bị camera hoặc nguồn video khác."""
        self.open(camera_index=camera_index)

    def reopen(self) -> None:
        """Mở lại camera hiện tại (hữu ích sau khi đóng hoặc sau lỗi ngắt kết nối)."""
        self.open(camera_index=self._camera_index)

    def get_preview_frame(
        self,
        *,
        to_rgb: bool = False,
        mirror: bool = False,
    ) -> Optional[np.ndarray]:
        """Lấy bản sao khung hình mới nhất để hiển thị.

        Mặc định trả về BGR gốc (``to_rgb=False, mirror=False``) để lớp giao diện
        chủ động chuyển màu hoặc lật gương ở bước hiển thị.
        """
        with self._lock:
            frame = self._latest_frame
        if frame is None:
            return None
        return to_preview_frame(frame, to_rgb=to_rgb, mirror=mirror)

    def get_preview_frame_if_new(
        self,
        last_frame_id: int,
        *,
        to_rgb: bool = False,
        mirror: bool = False,
    ) -> tuple[Optional[np.ndarray], int]:
        """Chỉ chuyển đổi và trả khung xem trước khi có khung hình mới từ camera."""
        with self._lock:
            fid = self._frame_id
            frame = self._latest_frame
        if frame is None or fid == last_frame_id:
            return None, fid
        return to_preview_frame(frame, to_rgb=to_rgb, mirror=mirror), fid

    def start_recording(self) -> None:
        """Bắt đầu một lượt thu mới với danh sách khung hình rỗng."""
        with self._lock:
            if self._state == CaptureState.RECORDING:
                # Bắt đầu lại lượt thu sạch nếu bị gọi chồng.
                self._recorded_frames = []
                return
            if self._state != CaptureState.READY or self._cap is None:
                raise CameraError(
                    "Camera chưa sẵn sàng để thu. Hãy mở hoặc mở lại camera trước.",
                    code="camera_not_ready",
                )
            self._recorded_frames = []
            self._recording = True
            self._state = CaptureState.RECORDING

        self._emit_state(CaptureState.RECORDING)

    def finish_recording(self, *, allow_empty: bool = False) -> list[np.ndarray]:
        """Kết thúc lượt thu hiện tại và trả về danh sách khung hình BGR gốc theo thời gian.

        Tắt cờ thu trước khi bàn giao danh sách để đảm bảo luồng đọc không ghi thêm
        khung hình vào lượt đã chốt.
        """
        with self._lock:
            if self._state == CaptureState.ERROR:
                err = self._last_error or CameraDisconnectedError("Camera đã mất kết nối.")
                raise err
            if not self._recording:
                raise CameraError(
                    "Hiện không có lượt thu nào đang chạy.",
                    code="not_recording",
                )

            # Tắt cờ thu trước khi tách danh sách bàn giao cho Khôi/Chung.
            self._recording = False
            frames = self._recorded_frames
            self._recorded_frames = []
            if self._cap is not None and not self._stop_event.is_set():
                self._state = CaptureState.READY
                next_state = CaptureState.READY
            else:
                self._state = CaptureState.CLOSED
                next_state = CaptureState.CLOSED

        self._emit_state(next_state)

        if not allow_empty and len(frames) == 0:
            raise EmptyClipError(
                "Lượt thu chưa ghi nhận được khung hình nào. Hãy giữ động tác lâu hơn rồi thử lại."
            )
        return frames

    def cancel_recording(self) -> None:
        """Hủy lượt thu đang chạy, xóa dữ liệu tạm và quay về trạng thái xem trước."""
        state_changed = False
        next_state = CaptureState.CLOSED
        with self._lock:
            self._recording = False
            self._recorded_frames = []
            if self._state == CaptureState.RECORDING:
                self._state = CaptureState.READY if self._cap is not None else CaptureState.CLOSED
                next_state = self._state
                state_changed = True

        if state_changed:
            self._emit_state(next_state)

    def close(self) -> None:
        """Dừng vòng đọc camera, hủy lượt thu dở (nếu có) và giải phóng thiết bị."""
        with self._lock:
            self._stop_event.set()
            self._recording = False
            self._recorded_frames = []
            thread = self._thread
            self._thread = None

        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

        with self._lock:
            cap = self._cap
            self._cap = None
            self._latest_frame = None
            prev_state = self._state
            self._state = CaptureState.CLOSED

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

        if prev_state != CaptureState.CLOSED:
            self._emit_state(CaptureState.CLOSED)

    def _handle_disconnect(self, cap: cv2.VideoCapture, reason: str) -> None:
        """Xử lý khi camera ngắt giữa chừng: hủy lượt dở, giải phóng thiết bị và báo lỗi."""
        err = CameraDisconnectedError(reason)
        with self._lock:
            # Nếu đã bị close() chủ động từ bên ngoài thì không ghi đè thành ERROR.
            if self._stop_event.is_set() or self._cap is not cap:
                return
            self._recording = False
            self._recorded_frames = []
            self._latest_frame = None
            self._cap = None
            self._last_error = err
            self._state = CaptureState.ERROR
            self._stop_event.set()

        try:
            cap.release()
        except Exception:
            pass

        self._emit_state(CaptureState.ERROR)
        self._emit_error(err)

    def _read_loop(self, cap: cv2.VideoCapture) -> None:
        """Vòng đọc camera duy nhất cho cả xem trước và thu clip."""
        consecutive_failures = 0
        last_ts = time.perf_counter()
        quality_counter = 0

        while not self._stop_event.is_set():
            try:
                ok, frame = cap.read()
            except Exception as exc:
                self._handle_disconnect(
                    cap,
                    f"Camera {self._camera_index} gặp lỗi khi đọc khung hình: {exc}",
                )
                return

            if not ok or not _is_valid_bgr_frame(frame):
                consecutive_failures += 1
                if consecutive_failures >= self._max_consecutive_failures:
                    self._handle_disconnect(
                        cap,
                        f"Mất tín hiệu từ camera {self._camera_index}. "
                        "Lượt thu hiện tại đã được hủy; hãy kiểm tra thiết bị và mở lại camera.",
                    )
                    return
                if self._read_interval_s > 0:
                    time.sleep(self._read_interval_s)
                continue

            consecutive_failures = 0
            now_ts = time.perf_counter()
            dt = now_ts - last_ts
            last_ts = now_ts
            inst_fps = (1.0 / dt) if dt > 1e-4 else 0.0

            frame_bgr = frame.copy()
            quality_counter += 1
            new_quality = analyze_frame_quality(frame_bgr) if (quality_counter % 15 == 1) else None

            with self._lock:
                if self._stop_event.is_set() or self._cap is not cap:
                    return
                self._latest_frame = frame_bgr
                self._frame_id += 1
                if inst_fps > 0.0:
                    self._measured_fps = (
                        inst_fps if self._measured_fps <= 0.0 else (0.85 * self._measured_fps + 0.15 * inst_fps)
                    )
                if new_quality is not None:
                    self._quality_info = new_quality
                if self._recording:
                    if self._max_frames is None or len(self._recorded_frames) < self._max_frames:
                        self._recorded_frames.append(frame_bgr)

            if self._on_frame is not None:
                try:
                    self._on_frame(frame_bgr)
                except Exception:
                    # Không để lỗi từ callback UI làm sập vòng đọc camera.
                    pass

            if self._read_interval_s > 0:
                time.sleep(self._read_interval_s)

    def __enter__(self) -> "WebcamCapture":
        if not self.is_open:
            self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _is_window_closed(window_name: str) -> bool:
    """Kiểm tra cửa sổ OpenCV đã bị người dùng đóng hay chưa (an toàn đa nền tảng)."""
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def _resize_with_label(frame_bgr: np.ndarray, label: str, width: int = 320, height: int = 240) -> np.ndarray:
    """Thu phóng ảnh và đóng khung tiêu đề phục vụ ảnh báo cáo nghiệm thu."""
    tile = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (width, 32), (20, 20, 20), -1)
    cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1, cv2.LINE_AA)
    return tile


def _run_self_check(
    source1: CameraSource = 0,
    source2: Optional[CameraSource] = None,
    *,
    record_seconds: float = 0.6,
    report_path: Optional[str] = "ket_qua_kiem_tra_capture.png",
) -> None:
    """Tự động kiểm tra toàn bộ quy trình mở, xem trước, thu 2 lượt, hủy, mở lại và giải phóng."""
    print("=== BẮT ĐẦU TỰ KIỂM TRA CAPTURE.PY ===")
    if isinstance(source1, int):
        detected = list_cameras(max_index=5)
        print("1. Dò thiết bị webcam:", detected if detected else f"không dò thêm được, thử trực tiếp camera {source1}")

    errors: list[CameraError] = []
    # Với nguồn file video .mp4, đặt nhịp đọc ~15ms để mô phỏng luồng camera thực tế
    interval = 0.015 if isinstance(source1, str) else 0.002
    cam = WebcamCapture(source1, read_interval_s=interval, on_error=errors.append)

    try:
        cam.open()
        assert cam.state == CaptureState.READY, f"Trạng thái sai sau open(): {cam.state}"
        preview_bgr = cam.get_preview_frame(to_rgb=False, mirror=False)
        preview_rgb_mirror = cam.get_preview_frame(to_rgb=True, mirror=True)
        assert preview_bgr is not None and preview_rgb_mirror is not None
        # Kiểm tra kênh Đỏ của BGR gốc ở góc trái trên khớp kênh Đỏ của RGB lật gương ở góc phải trên
        assert int(preview_bgr[0, 0, 2]) == int(preview_rgb_mirror[0, -1, 0]), "Sai lệch kênh màu BGR -> RGB mirror!"
        print(f"2. Mở nguồn '{source1}' & kiểm tra màu BGR/RGB mirror: OK | shape={preview_bgr.shape}, dtype={preview_bgr.dtype}")

        # Lượt 1
        cam.start_recording()
        time.sleep(record_seconds)
        turn1 = cam.finish_recording()
        print(f"3. Thu lượt 1: OK | {len(turn1)} frames BGR gốc")

        # Thử bắt đầu rồi hủy giữa lượt
        cam.start_recording()
        time.sleep(min(0.2, record_seconds / 2))
        cam.cancel_recording()
        assert not cam.is_recording and cam.recorded_frame_count == 0
        print("4. Hủy giữa lượt (cancel_recording): OK | buffer đã xóa sạch")

        # Đóng và mở lại (hoặc chuyển sang nguồn thứ 2 nếu truyền vào)
        cam.close()
        assert cam.state == CaptureState.CLOSED
        if source2 is not None:
            cam.select_camera(source2)
        else:
            cam.reopen()
        assert cam.state == CaptureState.READY
        print(f"5. Đóng và mở lại nguồn '{cam.camera_index}': OK")

        # Lượt 2
        cam.start_recording()
        time.sleep(record_seconds)
        turn2 = cam.finish_recording()
        print(f"6. Thu lượt 2: OK | {len(turn2)} frames BGR gốc")

        if report_path:
            p1_preview_as_bgr = cv2.cvtColor(
                to_preview_frame(turn1[len(turn1) // 2], to_rgb=True, mirror=True),
                cv2.COLOR_RGB2BGR,
            )
            row1 = np.hstack([
                _resize_with_label(turn1[0], f"Luot 1 - Dau (BGR goc #{1})"),
                _resize_with_label(turn1[-1], f"Luot 1 - Cuoi (BGR goc #{len(turn1)})"),
                _resize_with_label(p1_preview_as_bgr, "Preview UI (Mirror + RGB)"),
            ])
            p2_preview_as_bgr = cv2.cvtColor(
                to_preview_frame(turn2[len(turn2) // 2], to_rgb=True, mirror=True),
                cv2.COLOR_RGB2BGR,
            )
            row2 = np.hstack([
                _resize_with_label(turn2[0], f"Luot 2 - Dau (BGR goc #{1})"),
                _resize_with_label(turn2[-1], f"Luot 2 - Cuoi (BGR goc #{len(turn2)})"),
                _resize_with_label(p2_preview_as_bgr, "Preview UI (Mirror + RGB)"),
            ])
            grid = np.vstack([row1, row2])
            out_file = Path(report_path)
            cv2.imwrite(str(out_file), grid)
            print(f"7. Đã xuất ảnh đối chiếu 2 lượt thu tại: {out_file.resolve()}")
    finally:
        cam.close()

    print("=== KẾT QUẢ: PASS TOÀN BỘ KIỂM TRA CAPTURE.PY ===")


def _run_interactive_demo(initial_camera: Optional[int] = None, save_dir: Optional[str] = None) -> None:
    """Công cụ tự nghiệm thu trực tiếp trên laptop của Huy.

    Phím điều khiển:
    - SPACE: Bắt đầu / Kết thúc lượt thu (in số frame, shape, dtype và kiểm tra màu).
    - C: Hủy lượt thu hiện tại.
    - R: Đóng và mở lại camera.
    - S: Chuyển sang camera kế tiếp (nếu laptop có nhiều camera).
    - Q / ESC: Thoát và giải phóng camera.
    """
    if initial_camera is not None:
        cam_ids = [initial_camera]
    else:
        cameras = list_cameras(max_index=5)
        cam_ids = cameras if cameras else [0]
    print("Các camera phát hiện được:", cam_ids)
    cam_pos = 0

    out_dir = Path(save_dir) if save_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    def on_err(err: CameraError) -> None:
        print(f"[LỖI THIẾT BỊ] ({err.code}) {err.message}")

    cam = WebcamCapture(camera_index=cam_ids[cam_pos], on_error=on_err)
    turn_index = 0
    window_name = "VSL Capture Test (SPACE: thu/dung | C: huy | R: mo lai | S: doi cam | Q: thoat)"

    try:
        cam.open()
        print(f"Camera {cam.camera_index} đã Sẵn sàng.")
        while True:
            preview = cam.get_preview_frame(to_rgb=False, mirror=True)
            if preview is None:
                preview = np.zeros((480, 640, 3), dtype=np.uint8)
                msg = (
                    f"LOI: {cam.last_error.message}"
                    if cam.last_error is not None
                    else "Khong co hinh anh. Nhan R de mo lai."
                )
                cv2.putText(preview, msg[:75], (16, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            else:
                if cam.is_recording:
                    status = f"DANG THU | {cam.recorded_frame_count} frames | SPACE: Ket thuc | C: Huy"
                    color = (0, 0, 255)
                else:
                    status = f"SAN SANG (Cam {cam.camera_index}) | SPACE: Bat dau | R: Mo lai | S: Doi cam"
                    color = (0, 220, 0)
                cv2.putText(preview, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

            cv2.imshow(window_name, preview)
            key = cv2.waitKey(15) & 0xFF

            if key in (27, ord("q")) or _is_window_closed(window_name):
                break
            elif key == 32:  # SPACE
                if cam.is_recording:
                    try:
                        frames = cam.finish_recording()
                        turn_index += 1
                        first_mean = frames[0].mean(axis=(0, 1)).round(1).tolist()
                        last_mean = frames[-1].mean(axis=(0, 1)).round(1).tolist()
                        print(
                            f"Lượt #{turn_index}: {len(frames)} frames | "
                            f"shape={frames[0].shape} | dtype={frames[0].dtype} | "
                            f"BGR TB đầu={first_mean}, cuối={last_mean}"
                        )
                        if out_dir is not None:
                            strip = np.hstack([
                                _resize_with_label(frames[0], f"Luot {turn_index} - Frame 1 (BGR)"),
                                _resize_with_label(frames[-1], f"Luot {turn_index} - Frame {len(frames)} (BGR)"),
                            ])
                            saved = out_dir / f"luot_{turn_index:02d}.png"
                            cv2.imwrite(str(saved), strip)
                            print(f"  -> Đã lưu ảnh kiểm tra đầu/cuối tại: {saved}")
                    except (EmptyClipError, CameraError) as exc:
                        print("Không chốt được lượt thu:", exc)
                else:
                    try:
                        cam.start_recording()
                        print("Đang thu lượt mới...")
                    except CameraError as exc:
                        print("Không bắt đầu thu được:", exc)
            elif key == ord("c"):
                cam.cancel_recording()
                print("Đã hủy lượt thu hiện tại.")
            elif key == ord("r"):
                try:
                    cam.reopen()
                    print(f"Đã mở lại camera {cam.camera_index}.")
                except CameraError as exc:
                    print("Mở lại camera thất bại:", exc)
            elif key == ord("s") and len(cam_ids) > 1:
                cam_pos = (cam_pos + 1) % len(cam_ids)
                try:
                    cam.select_camera(cam_ids[cam_pos])
                    print(f"Đã chuyển sang camera {cam.camera_index}.")
                except CameraError as exc:
                    print("Chuyển camera thất bại:", exc)
    finally:
        cam.close()
        cv2.destroyAllWindows()
        print("Đã đóng và giải phóng camera.")


def _parse_source(val: str) -> CameraSource:
    return int(val) if val.isdigit() else val


def _main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra & nghiệm thu module webcam VSL (capture.py)")
    parser.add_argument("--camera", type=int, default=None, help="Chỉ số camera muốn mở (ví dụ: 0, 1)")
    parser.add_argument("--save-dir", type=str, default=None, help="Thư mục lưu ảnh frame đầu/cuối mỗi lượt thu")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Chạy kịch bản tự kiểm tra tự động (không cần bấm phím) và xuất ảnh đối chiếu",
    )
    parser.add_argument("--source", type=str, default="0", help="Nguồn cho --self-check (chỉ số camera hoặc đường dẫn .mp4)")
    parser.add_argument("--source2", type=str, default=None, help="Nguồn lượt 2 cho --self-check (tuỳ chọn)")
    parser.add_argument(
        "--report",
        type=str,
        default="ket_qua_kiem_tra_capture.png",
        help="Đường dẫn ảnh báo cáo khi chạy --self-check",
    )
    args = parser.parse_args()

    if args.self_check:
        src1 = _parse_source(args.source)
        src2 = _parse_source(args.source2) if args.source2 is not None else None
        _run_self_check(src1, src2, report_path=args.report)
    else:
        _run_interactive_demo(initial_camera=args.camera, save_dir=args.save_dir)


if __name__ == "__main__":
    _main()
