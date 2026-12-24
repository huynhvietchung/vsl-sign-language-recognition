"""Bộ kiểm thử cho tính năng nhận diện liên tục nhiều ký hiệu & hoàn thiện câu nói.

Chạy bằng:
    python -m unittest -v test_continuous.py
"""

from __future__ import annotations

import threading
import unittest
from unittest.mock import patch

import numpy as np

import capture
from app import VSLAppController
from capture import WebcamCapture, analyze_frame_quality
from segmenter import (
    AutoSignSegmenter,
    HandObservation,
    render_hand_overlay,
    split_continuous_clip,
    trim_dead_hand_frames,
)
from sentence import (
    PolishResult,
    complete_vsl_sentence_offline,
    polish_sentence_ai,
    polish_sentence_offline,
)
from tts import VietnameseTTS
from ui import UIStateModel


def make_still_frame(level: int = 30, *, h: int = 120, w: int = 160) -> np.ndarray:
    return np.full((h, w, 3), level, dtype=np.uint8)


def make_moving_frame(step: int, *, h: int = 120, w: int = 160) -> np.ndarray:
    """Tạo khung hình có khối sáng di chuyển rõ rệt để kích hoạt phát hiện chuyển động."""
    frame = np.full((h, w, 3), 25, dtype=np.uint8)
    x0 = (step * 22) % (w - 50)
    y0 = (step * 13) % (h - 50)
    frame[y0 : y0 + 50, x0 : x0 + 50] = (230, 230, 230)
    return frame


class FakeVideoCapture:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def set(self, *_args) -> bool:
        return True

    def read(self):
        if self.released:
            return False, None
        return True, self._frame.copy()

    def release(self) -> None:
        self.released = True


class TestAutoSignSegmenter(unittest.TestCase):
    def test_segments_two_consecutive_signs_with_pause(self) -> None:
        seg = AutoSignSegmenter(
            start_threshold=0.03,
            stop_threshold=0.015,
            start_confirm_frames=2,
            pause_duration_s=0.5,
            min_clip_frames=6,
            pre_roll_frames=4,
            tail_keep_frames=2,
            cooldown_s=0.2,
        )

        clips: list[list[np.ndarray]] = []
        t = 0.0
        dt = 0.05  # 20 FPS

        # Nền tĩnh ban đầu
        for _ in range(6):
            self.assertIsNone(seg.feed(make_still_frame(), timestamp=t))
            t += dt
        self.assertEqual(seg.state, "idle")

        # Ký hiệu 1: chuyển động 10 khung -> dừng 14 khung (0.7s >= 0.5s)
        for i in range(10):
            res = seg.feed(make_moving_frame(i), timestamp=t)
            if res is not None:
                clips.append(res)
            t += dt
        self.assertEqual(seg.state, "signing")

        for _ in range(14):
            res = seg.feed(make_still_frame(), timestamp=t)
            if res is not None:
                clips.append(res)
            t += dt

        self.assertEqual(len(clips), 1)
        self.assertGreaterEqual(len(clips[0]), 6)

        # Qua cooldown
        for _ in range(6):
            self.assertIsNone(seg.feed(make_still_frame(), timestamp=t))
            t += dt
        self.assertEqual(seg.state, "idle")

        # Ký hiệu 2: chuyển động 10 khung -> dừng 14 khung
        for i in range(10):
            res = seg.feed(make_moving_frame(i + 50), timestamp=t)
            if res is not None:
                clips.append(res)
            t += dt
        for _ in range(14):
            res = seg.feed(make_still_frame(), timestamp=t)
            if res is not None:
                clips.append(res)
            t += dt

        self.assertEqual(len(clips), 2)
        self.assertGreaterEqual(len(clips[1]), 6)

    def test_auto_exposure_brightness_jump_does_not_false_trigger(self) -> None:
        """Độ sáng toàn khung tăng/giảm đột ngột (auto-exposure) không được kích hoạt thu nhầm."""
        seg = AutoSignSegmenter(start_threshold=0.03, stop_threshold=0.015, start_confirm_frames=2)
        levels = [30, 30, 85, 140, 195, 120, 50, 50]
        for idx, lv in enumerate(levels):
            res = seg.feed(make_still_frame(level=lv), timestamp=idx * 0.05)
            self.assertIsNone(res)
            self.assertEqual(seg.state, "idle")

    def test_hand_guided_ignores_background_motion_handles_static_sign_and_hand_drop(self) -> None:
        """Khi có HandTracker: bỏ qua chuyển động nền, bắt được ký hiệu tĩnh, không lặp từ & bỏ qua lúc hạ tay."""
        current_obs = {"obs": HandObservation(hands_count=0)}

        seg = AutoSignSegmenter(
            start_confirm_frames=2,
            pause_duration_s=0.4,
            min_clip_frames=6,
            pre_roll_frames=3,
            tail_keep_frames=8,
            hand_lost_grace_s=0.2,
            min_hand_frames=5,
            hand_detector=lambda _f, _t: current_obs["obs"],
        )

        t = 0.0
        dt = 0.05

        # 1. Chuyển động nền mạnh nhưng không có bàn tay -> tuyệt đối không thu
        for i in range(10):
            self.assertIsNone(seg.feed(make_moving_frame(i), timestamp=t))
            t += dt
        self.assertEqual(seg.state, "idle")

        # 2. Giơ tay làm ký hiệu tĩnh (ví dụ số "5", giữ yên tay speed=0.02 trong 0.55s)
        fake_lms = tuple((0.5, 0.45) for _ in range(21))
        current_obs["obs"] = HandObservation(
            hands_count=1,
            boxes_norm=((0.35, 0.3, 0.65, 0.65),),
            landmarks_norm=(fake_lms,),
            landmark_speed=0.02,
            mean_wrist_y=0.50,
        )
        emitted_static: list[list[np.ndarray]] = []
        for _ in range(14):
            clip = seg.feed(make_still_frame(60), timestamp=t)
            if clip is not None:
                emitted_static.append(clip)
            t += dt

        self.assertEqual(len(emitted_static), 1)
        # Các khung giữ dáng tay tĩnh phải được bảo toàn (>= 10 khung), không bị cắt cụt
        self.assertGreaterEqual(len(emitted_static[0]), 10)
        self.assertEqual(seg.state, "armed")

        # 3. Tiếp tục giữ yên tay thêm 1 giây -> ở trạng thái armed, KHÔNG phát sinh clip lặp
        for _ in range(20):
            self.assertIsNone(seg.feed(make_still_frame(60), timestamp=t))
            t += dt
        self.assertEqual(seg.state, "armed")

        # 4. Người dùng hạ thẳng tay xuống nghỉ (speed cao trong vài khung rồi mất tay ở đáy ảnh) -> bỏ qua clip rác
        for step in range(4):
            wy = 0.55 + step * 0.09  # đi xuống tới 0.82
            current_obs["obs"] = HandObservation(
                hands_count=1,
                landmark_speed=0.45,
                mean_wrist_y=wy,
            )
            self.assertIsNone(seg.feed(make_moving_frame(step), timestamp=t))
            t += dt

        current_obs["obs"] = HandObservation(hands_count=0)
        for _ in range(8):
            self.assertIsNone(seg.feed(make_still_frame(60), timestamp=t))
            t += dt

    def test_trim_dead_frames_quality_and_overlay_helpers(self) -> None:
        frames = [make_still_frame(i * 5 + 20) for i in range(20)]
        flags = [False] * 5 + [True] * 8 + [False] * 7
        trimmed = trim_dead_hand_frames(frames, flags, margin_frames=2, min_hand_frames=5, min_keep_frames=8)
        # Giữ từ index 3 đến index 15 (12 khung), gọt bỏ khoảng trống đầu/cuối
        self.assertEqual(len(trimmed), 12)

        dark_code, _, dark_msg = analyze_frame_quality(make_still_frame(15))
        self.assertEqual(dark_code, "too_dark")
        self.assertTrue(len(dark_msg) > 0)

        bright_code, _, _ = analyze_frame_quality(make_still_frame(245))
        self.assertEqual(bright_code, "too_bright")

        good_frame = make_moving_frame(1)
        good_frame[:, :80] = 90
        ok_code, _, _ = analyze_frame_quality(good_frame)
        self.assertEqual(ok_code, "ok")

        # Overlay không làm biến đổi mảng ảnh xem trước gốc
        src_rgb = np.full((120, 160, 3), 100, dtype=np.uint8)
        src_copy = src_rgb.copy()
        obs = HandObservation(
            hands_count=1,
            boxes_norm=((0.2, 0.2, 0.5, 0.6),),
            landmarks_norm=(tuple((0.3 + i * 0.005, 0.3 + i * 0.005) for i in range(21)),),
        )
        out_rgb = render_hand_overlay(src_rgb, obs, is_recording=True, recorded_frames=18, fps=29.8)
        np.testing.assert_array_equal(src_rgb, src_copy)
        self.assertFalse(np.array_equal(out_rgb, src_rgb))

    def test_fluent_multi_sign_valley_splitting(self) -> None:
        """Ký liền mạch 3 từ chỉ chững nhẹ giữa các từ (không dừng hẳn 0.65s) vẫn tách ra đủ 3 clip."""
        frames = [make_still_frame(40) for _ in range(75)]
        # 3 đỉnh vận tốc rõ rệt (từ 1: 0..22, đáy 23..26, từ 2: 27..48, đáy 49..52, từ 3: 53..74)
        energies: list[float] = []
        for idx in range(75):
            if 4 <= idx <= 18 or 29 <= idx <= 44 or 55 <= idx <= 70:
                energies.append(0.55)
            else:
                energies.append(0.05)

        sub_clips = split_continuous_clip(frames, energies, min_subclip_frames=18, min_total_frames=44)
        self.assertEqual(len(sub_clips), 3)
        for sub in sub_clips:
            self.assertGreaterEqual(len(sub), 18)

        # Nếu chỉ giữ yên 1 ký hiệu tĩnh trong 60 khung -> KHÔNG bị cắt vụn
        static_energies = [0.35] * 6 + [0.03] * 54
        single_clip = split_continuous_clip(frames[:60], static_energies, min_subclip_frames=18, min_total_frames=44)
        self.assertEqual(len(single_clip), 1)


class TestSentencePolishing(unittest.TestCase):
    def test_offline_vsl_grammar_completes_natural_vietnamese_sentences(self) -> None:
        self.assertEqual(
            polish_sentence_offline(["buổi sáng", "học sinh", "đi", "trường học"]),
            "Buổi sáng, học sinh đi đến trường học.",
        )
        self.assertEqual(
            complete_vsl_sentence_offline(["em", "sốt", "ho"]),
            "Em đang bị sốt và ho.",
        )
        self.assertEqual(
            complete_vsl_sentence_offline(["đi", "trường học", "xe đạp"]),
            "Tôi đi đến trường học bằng xe đạp.",
        )
        self.assertEqual(
            complete_vsl_sentence_offline(["buổi trưa", "em", "cơm", "nước hoa quả"]),
            "Buổi trưa, em ăn cơm và uống nước hoa quả.",
        )
        self.assertEqual(
            complete_vsl_sentence_offline(["phòng khách", "sạch"]),
            "Phòng khách rất sạch.",
        )
        self.assertEqual(polish_sentence_offline("  đang   làm gì?  "), "Đang làm gì?")
        self.assertEqual(polish_sentence_offline([]), "")

    def test_ai_polishing_falls_back_to_vsl_grammar_without_api_key(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            res = polish_sentence_ai(
                "buổi sáng học sinh đi trường học",
                api_key="",
                env_path=None,
            )
        self.assertFalse(res.used_ai)
        self.assertEqual(res.text, "Buổi sáng, học sinh đi đến trường học.")


class TestContinuousSentenceWorkflow(unittest.TestCase):
    def test_auto_mode_builds_sentence_replaces_last_word_polishes_and_speaks(self) -> None:
        fake_cap = FakeVideoCapture(make_still_frame())
        spoken: list[str] = []
        tts = VietnameseTTS(backend=lambda txt, _s: spoken.append(txt))
        ui = UIStateModel()
        seg = AutoSignSegmenter(
            start_threshold=0.03,
            stop_threshold=0.015,
            start_confirm_frames=2,
            pause_duration_s=0.4,
            min_clip_frames=5,
            pre_roll_frames=3,
            cooldown_s=0.1,
        )

        preds = iter(
            [
                {"status": "ok", "suggestions": [("buổi sáng", 0.70), ("buổi chiều", 0.20)]},
                {"status": "ok", "suggestions": [("cô giáo", 0.55), ("học sinh", 0.35)]},
                {"status": "uncertain", "suggestions": []},
                {"status": "ok", "suggestions": [("đi", 0.80), ("chạy", 0.10)]},
            ]
        )

        def fake_predict(_frames):
            return next(preds)

        def fake_polish(text: str) -> PolishResult:
            return PolishResult(
                text="Buổi sáng, học sinh đi học.",
                used_ai=True,
                message="Đã hoàn thiện câu tự nhiên bằng AI.",
            )

        with patch.object(capture.cv2, "VideoCapture", return_value=fake_cap):
            cam = WebcamCapture(0, read_interval_s=0.01)
            ctrl = VSLAppController(
                capture=cam,
                tts=tts,
                predict_fn=fake_predict,
                polish_fn=fake_polish,
                segmenter=seg,
                auto_mode=True,
                ui_model=ui,
            )
            try:
                self.assertTrue(ctrl.open_camera(0))
                t = 0.0
                dt = 0.05

                def feed_one_sign(offset: int) -> None:
                    nonlocal t
                    for _ in range(4):
                        ctrl.handle_frame(make_still_frame(), timestamp=t)
                        t += dt
                    for i in range(8):
                        ctrl.handle_frame(make_moving_frame(i + offset), timestamp=t)
                        t += dt
                    for _ in range(12):
                        ctrl.handle_frame(make_still_frame(), timestamp=t)
                        t += dt

                # Ký từ 1 -> "buổi sáng"
                feed_one_sign(0)
                self.assertTrue(ctrl.wait_auto_idle(timeout=2.0))
                self.assertEqual(ui.sentence_words, ["buổi sáng"])
                self.assertEqual(ui.sentence_text, "Buổi sáng.")

                # Ký từ 2 -> Top-1 "cô giáo", người dùng bấm Top-2 "học sinh" để sửa nhanh từ cuối
                feed_one_sign(20)
                self.assertTrue(ctrl.wait_auto_idle(timeout=2.0))
                self.assertEqual(ui.sentence_words, ["buổi sáng", "cô giáo"])
                ui.select_suggestion(1)
                self.assertEqual(ui.sentence_words, ["buổi sáng", "học sinh"])

                # Ký từ 3 bị uncertain -> không làm mất câu đã ghép
                feed_one_sign(40)
                self.assertTrue(ctrl.wait_auto_idle(timeout=2.0))
                self.assertEqual(ui.sentence_words, ["buổi sáng", "học sinh"])

                # Ký từ 4 -> "đi" -> câu hoàn chỉnh tự động: "Buổi sáng, học sinh đi."
                feed_one_sign(60)
                self.assertTrue(ctrl.wait_auto_idle(timeout=2.0))
                self.assertEqual(ui.sentence_text, "Buổi sáng, học sinh đi.")

                # Ngừng ký sau 1.6s -> hệ thống TỰ ĐỘNG đọc to cả câu hoàn chỉnh mà không cần bấm nút!
                with patch("app.load_gemini_api_key", return_value=None):
                    self.assertFalse(ctrl.check_auto_complete_sentence(now=t + 0.5))
                    self.assertTrue(ctrl.check_auto_complete_sentence(now=t + 1.8))
                self.assertTrue(tts.wait_idle(timeout=2.0))
                self.assertEqual(spoken, ["Buổi sáng, học sinh đi."])
                self.assertTrue(ui.sentence_finalized)

                # Người dùng vẫn có thể bấm Hoàn thiện (AI) hoặc Đọc lại bất kỳ lúc nào
                pw = ctrl.handle_polish_sentence(ui.sentence_text)
                self.assertIsNotNone(pw)
                assert pw is not None
                pw.join(timeout=2.0)
                self.assertEqual(ui.sentence_text, "Buổi sáng, học sinh đi học.")

                confirmed = ui.confirm_sentence()
                self.assertIsNotNone(confirmed)
                assert confirmed is not None
                self.assertTrue(ctrl.handle_confirm(*confirmed))
                self.assertIsNone(ui.confirm_sentence())
                self.assertTrue(tts.wait_idle(timeout=2.0))
                self.assertEqual(spoken, ["Buổi sáng, học sinh đi.", "Buổi sáng, học sinh đi học."])

                # Nút Đọc lại (replay) luôn cho phép phát lại câu hiện tại
                replayed = ui.replay_sentence()
                self.assertIsNotNone(replayed)
                assert replayed is not None
                self.assertTrue(ctrl.handle_confirm(*replayed))
                self.assertTrue(tts.wait_idle(timeout=2.0))
                self.assertEqual(len(spoken), 3)

                # Xóa từ cuối & xóa câu
                ui.undo_last_word()
                self.assertNotEqual(ui.sentence_text, "Buổi sáng, học sinh đi học.")
                ui.clear_sentence()
                self.assertEqual(ui.sentence_text, "")
            finally:
                ctrl.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
