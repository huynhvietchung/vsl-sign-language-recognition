"""Bộ kiểm thử tự động nghiệm thu phần việc của Huy (capture.py).

Chạy bằng:
    python test_capture.py
hoặc:
    python -m unittest -v test_capture.py
"""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import capture
from capture import (
    CameraBusyError,
    CameraDisconnectedError,
    CameraError,
    CaptureState,
    EmptyClipError,
    WebcamCapture,
    list_cameras,
    to_preview_frame,
)


def make_bgr_frame(value: int, *, h: int = 16, w: int = 24) -> np.ndarray:
    """Tạo khung hình BGR uint8 đơn giản gắn nhãn số thứ tự vào pixel [0, 0, 0]."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = value % 256
    img[:, :, 1] = (value // 256) % 256
    img[:, :, 2] = 200  # kênh đỏ cố định để kiểm tra màu
    return img


class FakeVideoCapture:
    """Giả lập cv2.VideoCapture có thể điều khiển lỗi mở, mất tín hiệu và nhịp đọc."""

    def __init__(
        self,
        index: int = 0,
        *,
        opened: bool = True,
        fail_first_frame: bool = False,
        disconnect_after: int | None = None,
        frame_factory=None,
        pause_event: threading.Event | None = None,
    ) -> None:
        self.index = index
        self._opened = opened
        self._fail_first_frame = fail_first_frame
        self._disconnect_after = disconnect_after
        self._frame_factory = frame_factory
        self._pause_event = pause_event
        self.read_count = 0
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def read(self):
        if self.released or not self._opened:
            return False, None
        if self._pause_event is not None and self.read_count > 0:
            # Cho phép test tạm dừng sau frame đầu tiên để kiểm tra lượt thu rỗng.
            while self._pause_event.is_set() and not self.released:
                time.sleep(0.005)
            if self.released:
                return False, None

        self.read_count += 1
        if self._fail_first_frame and self.read_count == 1:
            return False, None
        if self._disconnect_after is not None and self.read_count > self._disconnect_after:
            return False, None

        if self._frame_factory is not None:
            frame = self._frame_factory(self.read_count)
        else:
            frame = make_bgr_frame(self.read_count)
        return True, frame

    def release(self) -> None:
        self.released = True


def wait_until(predicate, timeout: float = 1.5, step: float = 0.005) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return False


class TestWebcamCapture(unittest.TestCase):
    def test_camera_busy_raises_and_releases(self) -> None:
        fake = FakeVideoCapture(0, opened=False)
        errors: list[CameraError] = []

        with patch.object(capture.cv2, "VideoCapture", return_value=fake):
            cam = WebcamCapture(0, on_error=errors.append)
            with self.assertRaises(CameraBusyError) as ctx:
                cam.open()

        self.assertEqual(ctx.exception.code, "camera_busy")
        self.assertEqual(cam.state, CaptureState.ERROR)
        self.assertEqual(len(errors), 1)
        self.assertTrue(fake.released)

    def test_first_frame_failure_does_not_report_ready(self) -> None:
        fake = FakeVideoCapture(0, opened=True, fail_first_frame=True)

        with patch.object(capture.cv2, "VideoCapture", return_value=fake):
            cam = WebcamCapture(0)
            with self.assertRaises(CameraError) as ctx:
                cam.open()

        self.assertEqual(ctx.exception.code, "first_frame_failed")
        self.assertFalse(cam.is_ready)
        self.assertEqual(cam.state, CaptureState.ERROR)
        self.assertTrue(fake.released)

    def test_color_channels_and_mirror_only_affect_preview(self) -> None:
        """Vật màu đỏ bên trái trong BGR (0,0,255) giữ nguyên khi thu, chỉ đổi ở preview."""
        asymmetric = np.zeros((10, 20, 3), dtype=np.uint8)
        asymmetric[:, :10] = (0, 0, 255)   # nửa trái: Đỏ (BGR)
        asymmetric[:, 10:] = (255, 0, 0)   # nửa phải: Xanh dương (BGR)

        fake = FakeVideoCapture(0, frame_factory=lambda _: asymmetric.copy())

        with patch.object(capture.cv2, "VideoCapture", return_value=fake):
            with WebcamCapture(0, read_interval_s=0.002) as cam:
                self.assertEqual(cam.state, CaptureState.READY)

                # Bản xem trước RGB + lật gương: nửa phải phải là Đỏ (RGB = 255, 0, 0)
                preview_rgb = cam.get_preview_frame(to_rgb=True, mirror=True)
                self.assertIsNotNone(preview_rgb)
                assert preview_rgb is not None
                np.testing.assert_array_equal(preview_rgb[0, 15], [255, 0, 0])
                np.testing.assert_array_equal(preview_rgb[0, 2], [0, 0, 255])

                # Thu clip: khung hình trả cho Chung phải giữ nguyên BGR gốc, không lật
                cam.start_recording()
                self.assertTrue(wait_until(lambda: cam.recorded_frame_count >= 3))
                frames = cam.finish_recording()

        self.assertGreaterEqual(len(frames), 3)
        for f in frames:
            self.assertEqual(f.dtype, np.uint8)
            self.assertEqual(f.shape, (10, 20, 3))
            np.testing.assert_array_equal(f[0, 2], [0, 0, 255])    # nửa trái vẫn là Đỏ BGR
            np.testing.assert_array_equal(f[0, 15], [255, 0, 0])   # nửa phải vẫn là Xanh BGR

        # Kiểm tra helper to_preview_frame không làm biến đổi frame gốc
        original_copy = frames[0].copy()
        _ = to_preview_frame(frames[0], to_rgb=True, mirror=True)
        np.testing.assert_array_equal(frames[0], original_copy)

    def test_two_consecutive_turns_have_no_data_leakage(self) -> None:
        """Nghiệm thu 2 lượt thu liên tiếp (giơ 1 ngón -> giơ 2 ngón): không lẫn dữ liệu."""
        phase = {"value": 10}  # lượt 1 mang nhãn 10..99, lượt 2 mang nhãn 200..250
        counter = {"n": 0}

        def factory(_):
            counter["n"] += 1
            return make_bgr_frame(phase["value"] + (counter["n"] % 50))

        fake = FakeVideoCapture(0, frame_factory=factory)

        with patch.object(capture.cv2, "VideoCapture", return_value=fake):
            with WebcamCapture(0, read_interval_s=0.002) as cam:
                # Lượt 1
                cam.start_recording()
                self.assertTrue(wait_until(lambda: cam.recorded_frame_count >= 5))
                turn1 = cam.finish_recording()
                self.assertEqual(cam.state, CaptureState.READY)
                self.assertFalse(cam.is_recording)

                # Đổi động tác sang lượt 2 và đợi preview cập nhật sang động tác mới
                phase["value"] = 200
                self.assertTrue(
                    wait_until(
                        lambda: (p := cam.get_preview_frame()) is not None and int(p[0, 0, 0]) >= 200
                    )
                )

                # Lượt 2
                cam.start_recording()
                self.assertTrue(wait_until(lambda: cam.recorded_frame_count >= 5))
                turn2 = cam.finish_recording()

        t1_vals = [int(f[0, 0, 0]) for f in turn1]
        t2_vals = [int(f[0, 0, 0]) for f in turn2]
        self.assertTrue(all(10 <= v < 100 for v in t1_vals), f"Lượt 1 có giá trị lạ: {t1_vals}")
        self.assertTrue(all(v >= 200 for v in t2_vals), f"Lượt 2 lẫn frame cũ: {t2_vals}")
        self.assertEqual(t1_vals, sorted(t1_vals))

    def test_cancel_recording_clears_buffer_and_returns_to_ready(self) -> None:
        fake = FakeVideoCapture(0)
        with patch.object(capture.cv2, "VideoCapture", return_value=fake):
            with WebcamCapture(0, read_interval_s=0.002) as cam:
                cam.start_recording()
                self.assertTrue(wait_until(lambda: cam.recorded_frame_count >= 3))
                cam.cancel_recording()

                self.assertEqual(cam.state, CaptureState.READY)
                self.assertFalse(cam.is_recording)
                self.assertEqual(cam.recorded_frame_count, 0)
                with self.assertRaises(CameraError):
                    cam.finish_recording()

                # Thu lại sau khi hủy phải hoạt động bình thường
                cam.start_recording()
                self.assertTrue(wait_until(lambda: cam.recorded_frame_count >= 2))
                frames = cam.finish_recording()
                self.assertGreaterEqual(len(frames), 2)

    def test_empty_recording_raises_empty_clip_error(self) -> None:
        pause = threading.Event()
        pause.set()
        fake = FakeVideoCapture(0, pause_event=pause)

        with patch.object(capture.cv2, "VideoCapture", return_value=fake):
            with WebcamCapture(0, read_interval_s=0.002) as cam:
                cam.start_recording()
                with self.assertRaises(EmptyClipError):
                    cam.finish_recording()
                self.assertEqual(cam.state, CaptureState.READY)
                self.assertFalse(cam.is_recording)

                # Nếu truyền allow_empty=True thì trả danh sách rỗng
                cam.start_recording()
                self.assertEqual(cam.finish_recording(allow_empty=True), [])
                pause.clear()

    def test_disconnect_mid_recording_notifies_and_allows_reopen(self) -> None:
        first_cam = FakeVideoCapture(0, disconnect_after=4)
        second_cam = FakeVideoCapture(0)
        created = [first_cam, second_cam]
        errors: list[CameraError] = []

        with patch.object(capture.cv2, "VideoCapture", side_effect=created):
            cam = WebcamCapture(
                0,
                max_consecutive_failures=2,
                read_interval_s=0.002,
                on_error=errors.append,
            )
            cam.open()
            cam.start_recording()

            # Chờ camera tự phát hiện mất tín hiệu
            self.assertTrue(wait_until(lambda: cam.state == CaptureState.ERROR))
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], CameraDisconnectedError)
            self.assertFalse(cam.is_recording)
            self.assertEqual(cam.recorded_frame_count, 0)
            self.assertTrue(first_cam.released)

            # Mở lại camera sau khi đã khắc phục thiết bị
            cam.reopen()
            self.assertEqual(cam.state, CaptureState.READY)
            self.assertIsNone(cam.last_error)

            cam.start_recording()
            self.assertTrue(wait_until(lambda: cam.recorded_frame_count >= 3))
            frames = cam.finish_recording()
            self.assertGreaterEqual(len(frames), 3)
            cam.close()
            self.assertTrue(second_cam.released)

    def test_select_camera_and_list_cameras(self) -> None:
        fakes = {
            0: FakeVideoCapture(0, opened=True),
            1: FakeVideoCapture(1, opened=False),
            2: FakeVideoCapture(2, opened=True),
        }

        def make_cap(idx: int):
            return FakeVideoCapture(idx, opened=fakes[idx]._opened) if idx in fakes else FakeVideoCapture(idx, opened=False)

        with patch.object(capture.cv2, "VideoCapture", side_effect=make_cap):
            available = list_cameras(max_index=4)
        self.assertEqual(available, [0, 2])

        cam0 = FakeVideoCapture(0, frame_factory=lambda _: make_bgr_frame(11))
        cam2 = FakeVideoCapture(2, frame_factory=lambda _: make_bgr_frame(22))
        with patch.object(capture.cv2, "VideoCapture", side_effect=[cam0, cam2]):
            cam = WebcamCapture(0, read_interval_s=0.002)
            cam.open()
            self.assertEqual(cam.camera_index, 0)

            cam.select_camera(2)
            self.assertTrue(cam0.released)
            self.assertEqual(cam.camera_index, 2)
            self.assertEqual(cam.state, CaptureState.READY)
            preview = cam.get_preview_frame()
            self.assertIsNotNone(preview)
            assert preview is not None
            self.assertEqual(int(preview[0, 0, 0]), 22)

            cam.close()
            self.assertTrue(cam2.released)


if __name__ == "__main__":
    unittest.main(verbosity=2)
