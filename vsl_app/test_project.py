"""Bộ kiểm thử tích hợp toàn hệ thống VSL (capture + infer + tts + ui + app).

Chạy bằng:
    python -m unittest -v test_project.py
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import capture
from app import VSLAppController
from capture import WebcamCapture
from infer import DEFAULT_MODELS_DIR, ModelLoadError, VSLPredictor, read_video_bgr
from tts import VietnameseTTS
from ui import MOCK_RESULTS, UIStateModel


class FakeVideoCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def set(self, *_args) -> bool:
        return True

    def read(self):
        if self.released:
            return False, None
        frame = self._frames[self._idx % len(self._frames)].copy()
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self.released = True


class TestVietnameseTTS(unittest.TestCase):
    def test_dedup_same_turn_and_allow_same_word_new_turn(self) -> None:
        spoken: list[str] = []
        active = {"count": 0, "overlap": False}

        def fake_backend(text: str, stop_event: threading.Event) -> None:
            active["count"] += 1
            if active["count"] > 1:
                active["overlap"] = True
            time.sleep(0.05)
            spoken.append(text)
            active["count"] -= 1

        tts = VietnameseTTS(backend=fake_backend)
        try:
            self.assertTrue(tts.speak("cảm ơn", turn_id="t1"))
            self.assertFalse(tts.speak("cảm ơn", turn_id="t1"))  # trùng lượt -> bỏ qua
            self.assertTrue(tts.speak("cảm ơn", turn_id="t2"))   # lượt mới cùng từ -> đọc bình thường
            self.assertTrue(tts.wait_idle(timeout=2.0))
        finally:
            tts.shutdown()

        self.assertFalse(active["overlap"])
        self.assertEqual(spoken, ["cảm ơn", "cảm ơn"])

    def test_backend_error_reports_status_and_shutdown_while_speaking(self) -> None:
        statuses: list[tuple[str, bool]] = []

        def failing_backend(_text: str, _stop: threading.Event) -> None:
            raise RuntimeError("Không có thiết bị âm thanh")

        tts = VietnameseTTS(on_status=lambda m, e: statuses.append((m, e)), backend=failing_backend)
        try:
            tts.speak("xin chào", turn_id="t1")
            self.assertTrue(tts.wait_idle(timeout=2.0))
        finally:
            tts.shutdown()

        self.assertTrue(any(is_err for _, is_err in statuses))

        # Kiểm tra đóng ứng dụng ngay khi đang đọc
        started = threading.Event()
        stopped = threading.Event()

        def slow_backend(_text: str, stop_event: threading.Event) -> None:
            started.set()
            stop_event.wait(timeout=5.0)
            stopped.set()

        tts2 = VietnameseTTS(backend=slow_backend)
        tts2.speak("đang phát âm dài", turn_id="t2")
        self.assertTrue(started.wait(timeout=1.0))
        tts2.shutdown(timeout=1.5)
        self.assertTrue(stopped.is_set())


class TestUIStateModel(unittest.TestCase):
    def test_khoa_acceptance_flow(self) -> None:
        """Chọn gợi ý thứ 2 -> sửa nội dung -> xác nhận -> lượt sau uncertain xóa sạch."""
        ui = UIStateModel()
        ui.set_processing("turn-1")
        self.assertFalse(ui.can_start)
        self.assertFalse(ui.can_confirm)

        self.assertTrue(ui.apply_result("turn-1", MOCK_RESULTS["ok"], latency_s=0.35))
        self.assertEqual(ui.phase, "result")
        self.assertEqual(ui.selected_text, "xin chào")
        self.assertTrue(ui.can_confirm)

        # Chọn gợi ý thứ hai và chỉnh sửa
        ui.select_suggestion(1)
        self.assertEqual(ui.selected_text, "cảm ơn")
        ui.set_selected_text("cảm ơn bạn")
        confirmed = ui.confirm()
        self.assertEqual(confirmed, ("turn-1", "cảm ơn bạn"))
        # Bấm xác nhận lần 2 trên cùng lượt phải bị vô hiệu hóa
        self.assertFalse(ui.can_confirm)
        self.assertIsNone(ui.confirm())

        # Lượt tiếp theo trả uncertain -> phải xóa sạch gợi ý và từ cũ
        ui.set_processing("turn-2")
        ui.apply_result("turn-2", MOCK_RESULTS["uncertain"])
        self.assertEqual(ui.suggestions, [])
        self.assertEqual(ui.selected_text, "")
        self.assertFalse(ui.can_confirm)
        self.assertTrue(ui.can_start)

        # Lỗi camera -> hiển thị lỗi kỹ thuật và khóa nút Bắt đầu
        ui.set_camera_error("Camera đang bận")
        self.assertEqual(ui.phase, "camera_error")
        self.assertFalse(ui.can_start)
        self.assertIsNotNone(ui.technical_error)


class TestAppIntegration(unittest.TestCase):
    def test_full_flow_and_stale_result_rejection(self) -> None:
        dummy_frames = [np.full((24, 32, 3), i * 10, dtype=np.uint8) for i in range(1, 6)]
        fake_cap = FakeVideoCapture(dummy_frames)
        spoken: list[str] = []

        tts = VietnameseTTS(backend=lambda txt, _s: spoken.append(txt))
        ui = UIStateModel()

        gate = threading.Event()
        call_count = {"n": 0}

        def controlled_predict(_frames):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return MOCK_RESULTS["ok"]
            # Lượt 2 cố tình trả chậm để kiểm tra hủy giữa chừng (stale result)
            gate.wait(timeout=2.0)
            return {"status": "ok", "suggestions": [("kết quả trễ", 0.99)]}

        with patch.object(capture.cv2, "VideoCapture", return_value=fake_cap):
            cam = WebcamCapture(0, read_interval_s=0.002)
            ctrl = VSLAppController(capture=cam, tts=tts, predict_fn=controlled_predict, ui_model=ui)
            try:
                self.assertTrue(ctrl.open_camera(0))
                t1 = ctrl.handle_start()
                self.assertIsNotNone(t1)
                time.sleep(0.03)
                w1 = ctrl.handle_finish()
                self.assertIsNotNone(w1)
                assert w1 is not None
                w1.join(timeout=2.0)

                self.assertEqual(ui.phase, "result")
                ui.select_suggestion(1)  # "cảm ơn"
                confirmed = ui.confirm()
                assert confirmed is not None
                self.assertTrue(ctrl.handle_confirm(*confirmed))
                self.assertFalse(ctrl.handle_confirm(*confirmed))  # chống đọc đúp
                self.assertTrue(tts.wait_idle(timeout=2.0))
                self.assertEqual(spoken, ["cảm ơn"])

                # Lượt 2: bấm Hủy khi mô hình đang suy luận -> kết quả đến muộn phải bị bỏ qua
                ctrl.handle_start()
                time.sleep(0.03)
                w2 = ctrl.handle_finish()
                self.assertIsNotNone(w2)
                assert w2 is not None
                ctrl.handle_cancel()
                gate.set()
                w2.join(timeout=2.0)

                self.assertEqual(ui.phase, "ready")
                self.assertEqual(ui.suggestions, [])
            finally:
                ctrl.shutdown()

        self.assertTrue(fake_cap.released)


class TestInfer432RealClips(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = VSLPredictor(DEFAULT_MODELS_DIR, mode="gan_85", use_dip=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.predictor.close()

    def test_missing_models_raises_model_load_error(self) -> None:
        with self.assertRaises(ModelLoadError):
            VSLPredictor("/tmp/thu_muc_khong_ton_tai_vsl")

    def test_empty_and_blank_clip_return_invalid_clip(self) -> None:
        self.assertEqual(self.predictor.predict_clip([]), {"status": "invalid_clip", "suggestions": []})
        blank = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(10)]
        self.assertEqual(self.predictor.predict_clip(blank), {"status": "invalid_clip", "suggestions": []})

    def test_real_test_videos_match_432_benchmark(self) -> None:
        b0128 = Path("/tmp/vsl_drive/B0128.mp4")
        b0127 = Path("/tmp/vsl_drive/B0127.mp4")
        if not (b0128.is_file() and b0127.is_file()):
            self.skipTest("Không có video mẫu B0127/B0128 trong /tmp/vsl_drive")

        # B0128: trong VSL_432_vs_349_ky_lai.csv là "Hiện đúng" -> "phòng khách"
        res_128 = self.predictor.predict_clip(read_video_bgr(b0128))
        self.assertEqual(res_128["status"], "ok")
        self.assertEqual(len(res_128["suggestions"]), 5)
        self.assertEqual(res_128["suggestions"][0][0], "phòng khách")

        # B0127: với ngưỡng gan_85 là "Mời ký lại" (uncertain), còn luon_hien đoán đúng "phòng khách"
        res_127_strict = self.predictor.predict_clip(read_video_bgr(b0127))
        self.assertEqual(res_127_strict, {"status": "uncertain", "suggestions": []})

        self.predictor.mode = "luon_hien"
        try:
            res_127_open = self.predictor.predict_clip(read_video_bgr(b0127))
        finally:
            self.predictor.mode = "gan_85"
        self.assertEqual(res_127_open["status"], "ok")
        self.assertEqual(res_127_open["suggestions"][0][0], "phòng khách")


if __name__ == "__main__":
    unittest.main(verbosity=2)
