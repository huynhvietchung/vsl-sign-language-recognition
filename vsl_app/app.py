"""Ứng dụng tích hợp trọn luồng demo VSL trên laptop (hỗ trợ nhận diện liên tục & hoàn thiện câu).

Nối liền các mảnh ghép:
    capture.py (webcam) -> segmenter.py (tự tách ký hiệu) -> infer.py (bản 432)
    -> ui.py (giao diện ghép câu) -> sentence.py (hoàn thiện câu) -> tts.py (đọc tiếng Việt)

Cách chạy trên laptop:
    python app.py                      # Mặc định: Tự động nhận diện liên tục + ghép câu
    python app.py --manual             # Khởi động ở chế độ Thủ công (Space để Bắt đầu/Kết thúc)
    python app.py --mode goc           # Ngưỡng 432 gốc (hiện chữ thường xuyên hơn)
    python app.py --mode luon_hien     # Luôn hiện Top-5 gợi ý
    python app.py --mock               # Chạy thử luồng webcam + UI + TTS không cần file trọng số
"""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

from capture import CameraError, EmptyClipError, WebcamCapture, list_cameras
from infer import DEFAULT_MODELS_DIR, ModelLoadError, VSLPredictor
from segmenter import AutoSignSegmenter, render_hand_overlay, trim_dead_hand_frames
from sentence import PolishResult, load_gemini_api_key, polish_sentence_ai
from tts import VietnameseTTS
from ui import MOCK_RESULTS, UIStateModel, VSLWindow

PredictFn = Callable[[Sequence[np.ndarray]], dict[str, Any]]
PolishFn = Callable[[str], PolishResult]


class VSLAppController:
    """Bộ điều phối độc lập giữa WebcamCapture, AutoSignSegmenter, Predictor, UI và VietnameseTTS.

    Hỗ trợ chạy cùng VSLWindow (Tkinter) hoặc chạy kiểm thử không cần màn hình
    với một UI adapter giả lập.
    """

    def __init__(
        self,
        *,
        capture: WebcamCapture,
        tts: VietnameseTTS,
        predict_fn: Optional[PredictFn] = None,
        polish_fn: Optional[PolishFn] = None,
        segmenter: Optional[AutoSignSegmenter] = None,
        auto_mode: bool = False,
        sentence_complete_delay_s: float = 1.5,
        ui_model: Optional[UIStateModel] = None,
        dispatch_ui: Optional[Callable[[Callable[[], None]], None]] = None,
        on_ui_refresh: Optional[Callable[[], None]] = None,
        on_camera_error_ui: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.capture = capture
        self.tts = tts
        self.predict_fn = predict_fn
        self.polish_fn: PolishFn = polish_fn or polish_sentence_ai
        self.segmenter = segmenter or AutoSignSegmenter()
        self.ui_model = ui_model or UIStateModel()
        self._dispatch_ui = dispatch_ui or (lambda fn: fn())
        self._on_ui_refresh = on_ui_refresh or (lambda: None)
        self._on_camera_error_ui = on_camera_error_ui

        self._lock = threading.Lock()
        self._turn_counter = 0
        self._active_turn_id: Optional[str] = None
        self._auto_mode = bool(auto_mode)
        self.sentence_complete_delay_s = float(sentence_complete_delay_s)
        self._auto_generation = 0
        self._pending_auto = 0
        self._manual_hand_flags: list[bool] = []
        self._last_word_added_ts: Optional[float] = None
        self._last_signing_ts: float = 0.0
        self._last_frame_ts: Optional[float] = None
        self._auto_finalizing_rev: Optional[int] = None
        self._closed = False
        self.latencies_s: list[float] = []

        self._auto_queue: queue.Queue[Optional[tuple[int, str, list[np.ndarray]]]] = queue.Queue()
        self._auto_worker = threading.Thread(
            target=self._auto_infer_loop,
            name="vsl-auto-infer-worker",
            daemon=True,
        )
        self._auto_worker.start()

        if self._auto_mode != self.ui_model.auto_mode:
            self.ui_model.set_auto_mode(self._auto_mode)

    @property
    def auto_mode(self) -> bool:
        with self._lock:
            return self._auto_mode

    @property
    def pending_auto_count(self) -> int:
        with self._lock:
            return self._pending_auto

    def _run_on_ui(self, fn: Callable[[], None]) -> None:
        if self._closed:
            return
        self._dispatch_ui(fn)

    def _notify_refresh(self) -> None:
        self._on_ui_refresh()

    def _drain_auto_queue_locked(self) -> None:
        """Xả hàng đợi clip tự động và tăng thế hệ để bỏ qua kết quả đang chạy dở."""
        self._auto_generation += 1
        while True:
            try:
                item = self._auto_queue.get_nowait()
                self._auto_queue.task_done()
                if item is not None:
                    self._pending_auto = max(0, self._pending_auto - 1)
            except queue.Empty:
                break

    def set_auto_mode(self, enabled: bool) -> None:
        """Chuyển qua lại giữa chế độ Tự động (liên tục) và Thủ công."""
        with self._lock:
            self._auto_mode = bool(enabled)
            self._active_turn_id = None
            self._drain_auto_queue_locked()
            pending = self._pending_auto

        self.capture.cancel_recording()
        self.segmenter.reset()

        def _update() -> None:
            self.ui_model.set_auto_mode(bool(enabled))
            self.ui_model.pending_inferences = pending
            self._notify_refresh()

        self._run_on_ui(_update)

    def handle_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        timestamp: Optional[float] = None,
    ) -> Optional[str]:
        """Nhận từng khung hình BGR gốc từ webcam để theo dõi bàn tay & tự động tách ký hiệu."""
        with self._lock:
            if self._closed:
                return None
            is_auto = self._auto_mode

        if not is_auto:
            obs = self.segmenter.observe_only(frame_bgr, timestamp=timestamp)
            if self.capture.is_recording:
                with self._lock:
                    self._manual_hand_flags.append(obs.hands_count > 0)
            return None

        if timestamp is not None:
            with self._lock:
                self._last_frame_ts = float(timestamp)
        clip_list = self.segmenter.feed_clips(frame_bgr, timestamp=timestamp)
        if self.segmenter.state == "signing":
            with self._lock:
                self._last_signing_ts = time.monotonic() if timestamp is None else float(timestamp)
        if not clip_list:
            return None

        now_ts = time.monotonic() if timestamp is None else float(timestamp)
        last_turn_id: Optional[str] = None
        with self._lock:
            if self._closed or not self._auto_mode:
                return None
            gen = self._auto_generation
            queued_items: list[tuple[int, str, list[np.ndarray]]] = []
            for clip_frames in clip_list:
                self._turn_counter += 1
                tid = f"auto-{self._turn_counter:04d}"
                last_turn_id = tid
                self._pending_auto += 1
                queued_items.append((gen, tid, clip_frames))
            self._last_signing_ts = now_ts
            pending = self._pending_auto

        for q_item in queued_items:
            self._auto_queue.put(q_item)

        def _update_pending() -> None:
            self.ui_model.update_auto_status(
                self.segmenter.state,
                recorded_frames=self.segmenter.recorded_frame_count,
                motion_level=self.segmenter.motion_level,
                pending_inferences=pending,
            )
            self._notify_refresh()

        self._run_on_ui(_update_pending)
        return last_turn_id

    def _auto_infer_loop(self) -> None:
        """Luồng nền tuần tự xử lý các clip được AutoSignSegmenter cắt ra."""
        while True:
            item = self._auto_queue.get()
            if item is None:
                self._auto_queue.task_done()
                break

            gen, turn_id, frames_bgr = item
            try:
                with self._lock:
                    stale = self._closed or gen != self._auto_generation
                    predict_fn = self.predict_fn

                if stale:
                    continue

                if predict_fn is None:
                    def _no_model() -> None:
                        self.ui_model.set_model_error(
                            "Chưa nạp được mô hình nhận diện. Kiểm tra các tệp trọng số trong thư mục models/."
                        )
                        self._notify_refresh()

                    self._run_on_ui(_no_model)
                    continue

                t_start = time.perf_counter()
                try:
                    result = predict_fn(frames_bgr)
                    latency_s = time.perf_counter() - t_start
                except Exception as exc:
                    err_msg = f"Lỗi suy luận mô hình: {exc}"

                    def _show_err() -> None:
                        with self._lock:
                            if self._closed or gen != self._auto_generation:
                                return
                        self.ui_model.set_model_error(err_msg)
                        self._notify_refresh()

                    self._run_on_ui(_show_err)
                    continue

                def _apply(res: dict[str, Any] = result, lat: float = latency_s) -> None:
                    with self._lock:
                        if self._closed or gen != self._auto_generation:
                            return
                        self.latencies_s.append(lat)
                        if res.get("status") == "ok" and res.get("suggestions"):
                            self._last_word_added_ts = (
                                self._last_frame_ts if self._last_frame_ts is not None else time.monotonic()
                            )
                        rem = self._pending_auto
                    self.ui_model.pending_inferences = rem
                    self.ui_model.apply_result(turn_id, res, latency_s=lat, auto_append=True)
                    self._notify_refresh()

                self._run_on_ui(_apply)
            finally:
                with self._lock:
                    self._pending_auto = max(0, self._pending_auto - 1)
                    rem_after = self._pending_auto
                self._auto_queue.task_done()

                def _sync_rem(r: int = rem_after) -> None:
                    self.ui_model.pending_inferences = r
                    self._notify_refresh()

                self._run_on_ui(_sync_rem)

    def wait_auto_idle(self, timeout: float = 5.0) -> bool:
        """Chờ toàn bộ clip trong hàng đợi tự động xử lý xong (hữu ích cho kiểm thử)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._auto_queue.unfinished_tasks == 0 and self.pending_auto_count == 0:
                return True
            time.sleep(0.02)
        return self._auto_queue.unfinished_tasks == 0 and self.pending_auto_count == 0

    def handle_camera_error(self, err: CameraError) -> None:
        """Nhận lỗi từ capture.py (có thể đến từ luồng đọc camera nền)."""
        with self._lock:
            self._active_turn_id = None
            self._drain_auto_queue_locked()
        self.segmenter.reset()

        def _update() -> None:
            if self._on_camera_error_ui is not None:
                self._on_camera_error_ui(err.message)
            else:
                self.ui_model.set_camera_error(err.message)
                self._notify_refresh()

        self._run_on_ui(_update)

    def handle_tts_status(self, message: str, is_error: bool) -> None:
        def _update() -> None:
            self.ui_model.set_audio_status(message, is_error=is_error)
            self._notify_refresh()

        self._run_on_ui(_update)

    def open_camera(self, camera_index: Optional[int] = None) -> bool:
        try:
            if camera_index is None:
                self.capture.open()
            else:
                self.capture.select_camera(camera_index)
            self.segmenter.reset()
            if self.auto_mode:
                self.ui_model.set_ready(
                    f"Camera {self.capture.camera_index} sẵn sàng (Chế độ Tự động: giơ tay ký, dừng ~1s để nối từ)."
                )
            else:
                self.ui_model.set_ready(f"Camera {self.capture.camera_index} đã sẵn sàng. Nhấn Bắt đầu để ký.")
            self._notify_refresh()
            return True
        except CameraError as err:
            self.handle_camera_error(err)
            return False

    def handle_start(self) -> Optional[str]:
        """Tạo mã lượt mới và bắt đầu thu từ webcam (chế độ Thủ công)."""
        if not self.capture.is_open:
            self.handle_camera_error(CameraError("Camera chưa mở. Hãy nhấn Mở lại camera."))
            return None

        with self._lock:
            self._turn_counter += 1
            turn_id = f"turn-{self._turn_counter:04d}"
            self._active_turn_id = turn_id
            self._manual_hand_flags = []

        try:
            self.capture.start_recording()
        except CameraError as err:
            self.handle_camera_error(err)
            return None

        self.ui_model.set_recording(turn_id, frame_count=0)
        self._notify_refresh()
        return turn_id

    def handle_finish(self) -> Optional[threading.Thread]:
        """Chốt danh sách khung hình từ capture.py và chạy suy luận trên luồng nền (chế độ Thủ công)."""
        with self._lock:
            turn_id = self._active_turn_id
        if turn_id is None:
            return None

        try:
            frames_bgr = self.capture.finish_recording()
        except EmptyClipError:
            self.ui_model.apply_result(turn_id, {"status": "invalid_clip", "suggestions": []})
            self._notify_refresh()
            return None
        except CameraError as err:
            self.handle_camera_error(err)
            return None

        with self._lock:
            hand_flags = list(self._manual_hand_flags)
            self._manual_hand_flags = []

        # Ở chế độ Thủ công, tự gọt bỏ khoảng trống đầu/cuối lúc tay đặt trên bàn phím bấm Space
        if self.segmenter.hand_tracking_active and len(hand_flags) == len(frames_bgr):
            frames_bgr = trim_dead_hand_frames(frames_bgr, hand_flags)

        if self.predict_fn is None:
            self.ui_model.set_model_error(
                "Chưa nạp được mô hình nhận diện. Kiểm tra các tệp trọng số trong thư mục models/."
            )
            self._notify_refresh()
            return None

        self.ui_model.set_processing(turn_id)
        self._notify_refresh()

        t_start = time.perf_counter()
        predict_fn = self.predict_fn

        def _worker() -> None:
            try:
                result = predict_fn(frames_bgr)
                latency_s = time.perf_counter() - t_start
            except Exception as exc:
                err_msg = f"Lỗi suy luận mô hình: {exc}"

                def _show_err() -> None:
                    with self._lock:
                        if self._closed or self._active_turn_id != turn_id:
                            return
                    self.ui_model.set_model_error(err_msg)
                    self._notify_refresh()

                self._run_on_ui(_show_err)
                return

            def _apply() -> None:
                with self._lock:
                    # Bỏ qua kết quả đến muộn nếu người dùng đã Hủy hoặc sang lượt mới
                    if self._closed or self._active_turn_id != turn_id:
                        return
                    self.latencies_s.append(latency_s)
                    if result.get("status") == "ok" and result.get("suggestions"):
                        self._last_word_added_ts = time.monotonic()
                self.ui_model.apply_result(turn_id, result, latency_s=latency_s, auto_append=True)
                self._notify_refresh()

            self._run_on_ui(_apply)

        worker = threading.Thread(target=_worker, name=f"vsl-infer-{turn_id}", daemon=True)
        worker.start()
        return worker

    def handle_cancel(self) -> None:
        """Hủy lượt đang thu hoặc bỏ qua kết quả của lượt/hàng đợi đang suy luận."""
        with self._lock:
            self._active_turn_id = None
            is_auto = self._auto_mode
            self._drain_auto_queue_locked()
        self.capture.cancel_recording()
        self.segmenter.reset()
        if self.capture.is_open:
            self.ui_model.pending_inferences = 0
            msg = (
                "Đã hủy lượt tự động đang chờ. Tiếp tục ký khi sẵn sàng."
                if is_auto
                else "Đã hủy lượt hiện tại. Nhấn Bắt đầu để thu lại."
            )
            self.ui_model.set_ready(msg)
        self._notify_refresh()

    def handle_resign(self) -> None:
        with self._lock:
            self._active_turn_id = None
        self.ui_model.request_resign()
        self._notify_refresh()

    def handle_confirm(self, turn_id: str, text: str) -> bool:
        """Gửi văn bản/câu người dùng đã xác nhận sang hàng đợi TTS (mỗi lượt đọc 1 lần)."""
        return self.tts.speak(text, turn_id=turn_id)

    def handle_polish_sentence(self, text: str, *, speak_after: bool = False) -> Optional[threading.Thread]:
        """Chạy hoàn thiện câu nói (AI hoặc bộ ngữ pháp VSL offline) trên luồng nền."""
        clean = (text or "").strip()
        if not clean:
            return None

        source_words = list(self.ui_model.sentence_words) if not self.ui_model.manual_sentence_override else clean
        self.ui_model.set_polishing(True)
        self._notify_refresh()
        polish_fn = self.polish_fn

        def _worker() -> None:
            arg = " ".join(source_words) if isinstance(source_words, list) and source_words else clean
            res = polish_fn(arg)

            def _apply() -> None:
                if self._closed:
                    return
                self.ui_model.apply_polished_sentence(res.text, res.message)
                if speak_after:
                    confirmed = self.ui_model.confirm_sentence(mark_finalized=True)
                    if confirmed is not None:
                        self.handle_confirm(*confirmed)
                self._notify_refresh()

            self._run_on_ui(_apply)

        worker = threading.Thread(target=_worker, name="vsl-polish-sentence", daemon=True)
        worker.start()
        return worker

    def check_auto_complete_sentence(self, *, now: Optional[float] = None) -> bool:
        """Tự động hoàn thiện & phát âm cả câu khi người dùng ngừng ký hết câu (~1.5 giây)."""
        if self._closed or not self.ui_model.auto_speak_sentence:
            return False
        if self.ui_model.polishing or not self.ui_model.can_confirm_sentence:
            return False
        if (
            self.segmenter.state == "signing"
            or self.pending_auto_count > 0
            or self.capture.is_recording
            or self.ui_model.phase in ("recording", "processing")
        ):
            return False

        t_now = time.monotonic() if now is None else float(now)
        with self._lock:
            last_word_ts = self._last_word_added_ts
            last_sign_ts = self._last_signing_ts
            if last_word_ts is None:
                return False
            quiet_elapsed = t_now - max(last_word_ts, last_sign_ts)
            if quiet_elapsed + 1e-6 < self.sentence_complete_delay_s:
                return False
            rev = self.ui_model.sentence_revision
            if self._auto_finalizing_rev == rev:
                return False
            self._auto_finalizing_rev = rev

        # Nếu có GEMINI_API_KEY thì biên tập AI rồi đọc; nếu không có thì đọc ngay câu đã hoàn thiện offline
        if load_gemini_api_key():
            self.handle_polish_sentence(self.ui_model.sentence_text, speak_after=True)
            return True

        confirmed = self.ui_model.confirm_sentence(mark_finalized=True)
        if confirmed is None:
            return False
        self.handle_confirm(*confirmed)
        self._notify_refresh()
        return True

    def shutdown(self) -> None:
        """Giải phóng sạch camera, luồng tự động và dừng TTS ngay cả khi đang phát âm."""
        with self._lock:
            self._closed = True
            self._active_turn_id = None
            self._drain_auto_queue_locked()
        self._auto_queue.put(None)
        if self._auto_worker.is_alive() and self._auto_worker is not threading.current_thread():
            self._auto_worker.join(timeout=2.0)
        self.capture.close()
        self.segmenter.close()
        self.tts.shutdown()


def _make_mock_predictor() -> PredictFn:
    mock_sequence = [
        {"status": "ok", "suggestions": [("buổi sáng", 0.78), ("buổi chiều", 0.12), ("buổi tối", 0.05)]},
        {"status": "ok", "suggestions": [("học sinh", 0.72), ("cô giáo", 0.15), ("thầy giáo", 0.08)]},
        {"status": "ok", "suggestions": [("đi", 0.81), ("chạy", 0.10), ("đứng", 0.05)]},
        {"status": "ok", "suggestions": [("trường học", 0.76), ("lớp học", 0.14), ("sân trường", 0.06)]},
        MOCK_RESULTS["uncertain"],
    ]
    idx = {"n": 0}

    def _predict(_frames: Sequence[np.ndarray]) -> dict[str, Any]:
        time.sleep(0.25)
        res = mock_sequence[idx["n"] % len(mock_sequence)]
        idx["n"] += 1
        return res

    return _predict


def run_desktop_app(
    *,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    mode: str = "ghep_cau",
    use_dip: bool = True,
    camera_index: Optional[int] = None,
    auto_mode: bool = True,
    pause_duration_s: float = 0.65,
    sentence_complete_delay_s: float = 1.5,
    mock: bool = False,
) -> None:
    cameras = list_cameras(max_index=3) if camera_index is None else [camera_index]
    cam_options = cameras if cameras else [0]
    initial_cam = camera_index if camera_index is not None else cam_options[0]
    if initial_cam not in cam_options:
        cam_options = [initial_cam] + cam_options

    predictor: Optional[VSLPredictor] = None
    predict_fn: Optional[PredictFn] = None
    startup_model_error: Optional[str] = None

    if mock:
        predict_fn = _make_mock_predictor()
    else:
        print(f"Đang nạp mô hình VSL từ {models_dir} (mode={mode}, dip={use_dip})...")
        try:
            t0 = time.perf_counter()
            predictor = VSLPredictor(models_dir=models_dir, mode=mode, use_dip=use_dip)
            predict_fn = predictor.predict_clip
            print(f"Đã nạp mô hình xong trong {time.perf_counter() - t0:.2f}s.")
        except ModelLoadError as exc:
            startup_model_error = str(exc)
            print("[LỖI NẠP MÔ HÌNH]", startup_model_error)

    # Khởi tạo nối các thành phần
    controller_box: dict[str, VSLAppController] = {}

    def on_cam_frame(frame_bgr: np.ndarray) -> None:
        ctrl = controller_box.get("ctrl")
        if ctrl is not None:
            ctrl.handle_frame(frame_bgr)

    def on_cam_err(err: CameraError) -> None:
        ctrl = controller_box.get("ctrl")
        if ctrl is not None:
            ctrl.handle_camera_error(err)

    def on_tts_status(msg: str, is_err: bool) -> None:
        ctrl = controller_box.get("ctrl")
        if ctrl is not None:
            ctrl.handle_tts_status(msg, is_err)

    cap = WebcamCapture(
        camera_index=initial_cam,
        width=640,
        height=480,
        fps=30,
        low_latency=True,
        prefer_mjpg=True,
        on_frame=on_cam_frame,
        on_error=on_cam_err,
    )
    tts = VietnameseTTS(on_status=on_tts_status)
    segmenter = AutoSignSegmenter(pause_duration_s=pause_duration_s, use_hand_tracker=True)

    def on_close() -> None:
        ctrl = controller_box.get("ctrl")
        if ctrl is not None:
            ctrl.shutdown()
        if predictor is not None:
            predictor.close()
        if ctrl is not None and ctrl.latencies_s:
            avg_lat = sum(ctrl.latencies_s) / len(ctrl.latencies_s)
            print(
                f"Thống kê phiên: {len(ctrl.latencies_s)} lượt nhận diện | "
                f"độ trễ TB={avg_lat:.2f}s (min={min(ctrl.latencies_s):.2f}s, max={max(ctrl.latencies_s):.2f}s)"
            )

    window = VSLWindow(
        on_start=lambda: controller_box["ctrl"].handle_start(),
        on_finish=lambda: controller_box["ctrl"].handle_finish(),
        on_cancel=lambda: controller_box["ctrl"].handle_cancel(),
        on_resign=lambda: controller_box["ctrl"].handle_resign(),
        on_confirm=lambda tid, txt: controller_box["ctrl"].handle_confirm(tid, txt),
        on_confirm_sentence=lambda tid, txt: controller_box["ctrl"].handle_confirm(tid, txt),
        on_polish_sentence=lambda txt: controller_box["ctrl"].handle_polish_sentence(txt),
        on_toggle_auto=lambda enabled: controller_box["ctrl"].set_auto_mode(enabled),
        on_reopen_camera=lambda idx: controller_box["ctrl"].open_camera(idx),
        on_close=on_close,
        camera_options=cam_options,
        initial_auto_mode=auto_mode,
        mock_mode=mock,
    )

    controller = VSLAppController(
        capture=cap,
        tts=tts,
        predict_fn=predict_fn,
        segmenter=segmenter,
        auto_mode=auto_mode,
        sentence_complete_delay_s=sentence_complete_delay_s,
        ui_model=window.model,
        dispatch_ui=window.call_on_ui,
        on_ui_refresh=window.refresh_ui,
        on_camera_error_ui=window.show_camera_error,
    )
    controller_box["ctrl"] = controller

    controller.open_camera(initial_cam)
    if startup_model_error is not None:
        window.show_model_error(startup_model_error)

    # Vòng cập nhật ảnh xem trước (30 FPS, chỉ vẽ lại khi có khung hình mới) trên luồng UI chính
    last_preview_fid = {"id": -1}

    def _poll_preview() -> None:
        if controller._closed:
            return
        if cap.is_open:
            frame_rgb, fid = cap.get_preview_frame_if_new(last_preview_fid["id"], to_rgb=True, mirror=True)
            obs = segmenter.latest_observation
            q_code, _luma, q_warn = cap.quality_info
            is_auto = controller.auto_mode
            is_rec = (segmenter.state == "signing") if is_auto else cap.is_recording
            rec_count = segmenter.recorded_frame_count if is_auto else cap.recorded_frame_count

            if frame_rgb is not None:
                last_preview_fid["id"] = fid
                annotated = render_hand_overlay(
                    frame_rgb,
                    obs,
                    is_recording=is_rec,
                    recorded_frames=rec_count,
                    fps=cap.measured_fps,
                    mirrored=True,
                )
                window.show_frame(annotated)

                window.model.update_capture_telemetry(
                    hands_count=obs.hands_count,
                    fps=cap.measured_fps,
                    lighting_code=q_code,
                    lighting_warning=q_warn,
                )
                if is_auto:
                    window.model.update_auto_status(
                        segmenter.state,
                        recorded_frames=rec_count,
                        motion_level=segmenter.motion_level,
                        pending_inferences=controller.pending_auto_count,
                    )
                elif cap.is_recording:
                    window.model.update_recorded_frames(rec_count)
                window.refresh_ui()
            controller.check_auto_complete_sentence()
        window.root.after(25, _poll_preview)

    window.root.after(25, _poll_preview)
    window.run()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Ứng dụng demo nhận diện Ngôn ngữ Ký hiệu Việt Nam (VSL)")
    parser.add_argument("--models-dir", type=str, default=str(DEFAULT_MODELS_DIR), help="Thư mục chứa trọng số mô hình")
    parser.add_argument(
        "--mode",
        choices=("ghep_cau", "gan_85", "goc", "luon_hien"),
        default="ghep_cau",
        help="Chế độ ngưỡng từ chối (mặc định: ghep_cau để nhận đủ các từ trong câu)",
    )
    parser.add_argument("--no-dip", action="store_true", help="Chạy bản 349 nhẹ hơn (không dùng nhánh DIP/HOG)")
    parser.add_argument("--camera", type=int, default=None, help="Chỉ số webcam muốn mở (ví dụ: 0, 1)")
    parser.add_argument("--manual", action="store_true", help="Khởi động ở chế độ Thủ công (thay vì Tự động liên tục)")
    parser.add_argument(
        "--pause-sec",
        type=float,
        default=0.65,
        help="Thời gian chững tay (giây) để tự ngắt từng từ trong câu (mặc định: 0.65)",
    )
    parser.add_argument(
        "--sentence-pause-sec",
        type=float,
        default=1.5,
        help="Thời gian ngừng ký (giây) để tự hoàn thiện và đọc to cả câu (mặc định: 1.5)",
    )
    parser.add_argument("--mock", action="store_true", help="Chạy thử luồng với dữ liệu dự đoán mẫu")
    args = parser.parse_args()

    run_desktop_app(
        models_dir=args.models_dir,
        mode=args.mode,
        use_dip=not args.no_dip,
        camera_index=args.camera,
        auto_mode=not args.manual,
        pause_duration_s=args.pause_sec,
        sentence_complete_delay_s=args.sentence_pause_sec,
        mock=args.mock,
    )


if __name__ == "__main__":
    _main()
