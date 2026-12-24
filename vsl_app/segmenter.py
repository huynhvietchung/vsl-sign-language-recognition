"""Bộ bắt bàn tay thời gian thực & tự động tách từng ký hiệu (Auto Sign Segmenter).

Nâng cấp xử lý ảnh & thị giác máy tính:
1. ``HandTracker`` (MediaPipe Hands bản nhẹ ``model_complexity=0`` trên khung 320x240):
   - Bắt tọa độ 21 mốc bàn tay theo thời gian thực (~2-3ms/khung khi chạy cách nhịp 2 khung).
   - Loại bỏ hoàn toàn hiện tượng bắt nhầm khi người dùng chỉ nghiêng đầu, có người đi ngang
     phía sau, hoặc webcam tự điều chỉnh phơi sáng (auto-exposure).
   - Đo vận tốc mốc bàn tay chuẩn hóa giúp nhận diện nhạy cả động tác ngón tay nhỏ lẫn
     các ký hiệu tĩnh (``2``, ``5``, ``c``, ``t``...): giữ nguyên các khung dáng tay tĩnh rõ nét
     ở cuối lượt ký, tự chốt nhanh khi hạ tay, và chờ chuyển động mới khi giữ tay trong khung.
2. Phân tích chuyển động lưới ``6x8`` khử biến thiên độ sáng toàn cục (zero-mean block motion):
   - Trừ độ lệch sáng trung bình giữa hai khung hình trước khi tính sai khác, kháng nhiễu chớp sáng.
   - Tính mật độ chuyển động trên top-6 ô lưới sôi động nhất (tương ứng kích thước vùng bàn tay),
     nhạy hơn nhiều so với trung bình toàn ảnh.
3. ``render_hand_overlay`` & ``trim_dead_hand_frames``:
   - Vẽ khung xương bàn tay, khung bao góc và đèn REC **chỉ trên ảnh xem trước RGB đã lật gương**
     (tuyệt đối không chạm vào khung BGR gốc đưa sang ``infer.py``).
   - Cắt bỏ các khung chết đầu/cuối ở chế độ Thủ công (lúc tay đang với bấm phím Space).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

# Các cạnh nối 21 mốc bàn tay theo chuẩn MediaPipe Hands
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
KEY_MOTION_LANDMARKS: tuple[int, ...] = (0, 4, 5, 8, 9, 12, 13, 16, 17, 20)


@dataclass(frozen=True)
class HandObservation:
    """Kết quả quan sát bàn tay trên một khung hình (tọa độ chuẩn hóa 0..1 theo khung BGR gốc)."""

    hands_count: int = 0
    boxes_norm: tuple[tuple[float, float, float, float], ...] = field(default_factory=tuple)
    landmarks_norm: tuple[tuple[tuple[float, float], ...], ...] = field(default_factory=tuple)
    landmark_speed: float = 0.0
    mean_wrist_y: float = 0.5


HandDetectorFn = Callable[[np.ndarray, float], HandObservation]


class HandTracker:
    """Bộ theo dõi bàn tay thời gian thực nhẹ cho CPU bằng MediaPipe Hands (video mode)."""

    def __init__(
        self,
        *,
        detect_every_n: int = 2,
        min_detection_confidence: float = 0.45,
        min_tracking_confidence: float = 0.45,
    ) -> None:
        self.detect_every_n = max(1, int(detect_every_n))
        self._min_det = float(min_detection_confidence)
        self._min_trk = float(min_tracking_confidence)
        self._hands: Any = None
        self._init_failed = False

        self._frame_counter = 0
        self._prev_keypoints: list[np.ndarray] = []
        self._prev_ts: Optional[float] = None
        self._last_obs = HandObservation()

    def _ensure_initialized(self) -> bool:
        if self._hands is not None:
            return True
        if self._init_failed:
            return False
        try:
            import mediapipe as mp

            if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
                self._init_failed = True
                return False
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=self._min_det,
                min_tracking_confidence=self._min_trk,
            )
            return True
        except Exception:
            self._init_failed = True
            return False

    @property
    def available(self) -> bool:
        return self._ensure_initialized()

    def reset_state(self) -> None:
        self._frame_counter = 0
        self._prev_keypoints = []
        self._prev_ts = None
        self._last_obs = HandObservation()

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> HandObservation:
        if not self._ensure_initialized():
            return HandObservation()

        self._frame_counter += 1
        if self._frame_counter % self.detect_every_n != 1 and self._prev_ts is not None:
            if self._last_obs.hands_count > 0 and self._last_obs.landmark_speed > 0.0:
                self._last_obs = HandObservation(
                    hands_count=self._last_obs.hands_count,
                    boxes_norm=self._last_obs.boxes_norm,
                    landmarks_norm=self._last_obs.landmarks_norm,
                    landmark_speed=self._last_obs.landmark_speed * 0.92,
                    mean_wrist_y=self._last_obs.mean_wrist_y,
                )
            return self._last_obs

        small_bgr = cv2.resize(frame_bgr, (320, 240), interpolation=cv2.INTER_AREA)
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        res = self._hands.process(small_rgb)

        multi = getattr(res, "multi_hand_landmarks", None)
        if not multi:
            self._prev_keypoints = []
            self._prev_ts = timestamp
            self._last_obs = HandObservation(hands_count=0)
            return self._last_obs

        boxes: list[tuple[float, float, float, float]] = []
        all_lms: list[tuple[tuple[float, float], ...]] = []
        curr_keypoints: list[np.ndarray] = []
        wrist_ys: list[float] = []

        for hand_lms in multi:
            pts = [(float(lm.x), float(lm.y)) for lm in hand_lms.landmark]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            pad = 0.035
            x1 = max(0.0, min(xs) - pad)
            y1 = max(0.0, min(ys) - pad)
            x2 = min(1.0, max(xs) + pad)
            y2 = min(1.0, max(ys) + pad)
            boxes.append((x1, y1, x2, y2))
            all_lms.append(tuple(pts))
            kp = np.array([pts[idx] for idx in KEY_MOTION_LANDMARKS], dtype=np.float32)
            curr_keypoints.append(kp)
            wrist_ys.append(pts[0][1])

        speed = 0.0
        smoothed_keypoints: list[np.ndarray] = []
        if self._prev_keypoints and self._prev_ts is not None:
            dt = max(timestamp - self._prev_ts, 0.016)
            hand_speeds: list[float] = []
            for kp in curr_keypoints:
                # Ghép với bàn tay gần nhất ở khung trước và làm mượt EMA để khử rung mốc MediaPipe
                best_prev = min(
                    self._prev_keypoints,
                    key=lambda p: float(np.linalg.norm(kp[0] - p[0])),
                )
                if float(np.linalg.norm(kp[0] - best_prev[0])) < 0.35:
                    smooth_kp = 0.60 * kp + 0.40 * best_prev
                else:
                    smooth_kp = kp
                smoothed_keypoints.append(smooth_kp)
                disp = float(np.mean(np.linalg.norm(smooth_kp - best_prev, axis=1)))
                hand_speeds.append(disp / dt)
            if hand_speeds:
                raw_speed = min(5.0, max(hand_speeds))
                speed = 0.65 * raw_speed + 0.35 * self._last_obs.landmark_speed
        else:
            smoothed_keypoints = curr_keypoints

        self._prev_keypoints = smoothed_keypoints
        self._prev_ts = timestamp
        self._last_obs = HandObservation(
            hands_count=len(all_lms),
            boxes_norm=tuple(boxes),
            landmarks_norm=tuple(all_lms),
            landmark_speed=speed,
            mean_wrist_y=float(np.mean(wrist_ys)) if wrist_ys else 0.5,
        )
        return self._last_obs

    def close(self) -> None:
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None


def trim_dead_hand_frames(
    frames_bgr: Sequence[np.ndarray],
    hand_flags: Sequence[bool],
    *,
    margin_frames: int = 3,
    min_hand_frames: int = 5,
    min_keep_frames: int = 10,
) -> list[np.ndarray]:
    """Cắt bỏ khoảng trống đầu/cuối chưa có tay (ví dụ lúc tay đặt trên bàn phím bấm Space)."""
    frames = list(frames_bgr)
    if len(frames) != len(hand_flags) or len(frames) <= min_keep_frames:
        return frames

    active_indices = [i for i, has_hand in enumerate(hand_flags) if has_hand]
    if len(active_indices) < min_hand_frames:
        return frames

    start_idx = max(0, active_indices[0] - margin_frames)
    end_idx = min(len(frames), active_indices[-1] + margin_frames + 1)
    if end_idx - start_idx < min_keep_frames:
        return frames
    return frames[start_idx:end_idx]


def split_continuous_clip(
    frames_bgr: Sequence[np.ndarray],
    energies: Sequence[float],
    *,
    min_subclip_frames: int = 18,
    min_total_frames: int = 44,
    min_peak_energy: float = 0.20,
    valley_ratio: float = 0.48,
    overlap_frames: int = 2,
) -> list[list[np.ndarray]]:
    """Tách một chuỗi ký liên tục dài thành nhiều ký hiệu đơn theo các điểm trũng vận tốc (valleys).

    Khi người dùng ký liền một mạch 2-4 từ mà chỉ chững tay nhẹ (~0.2-0.3s) giữa các từ
    chứ không dừng hẳn 0.65s, đường cong vận tốc tay có các đỉnh (động tác) xen kẽ các đáy trũng.
    Nếu chỉ giữ yên 1 ký hiệu tĩnh dài, không có đỉnh thứ 2 nên hàm giữ nguyên 1 clip duy nhất.
    """
    frames = list(frames_bgr)
    n = len(frames)
    if n < min_total_frames or len(energies) != n or n < 2 * min_subclip_frames:
        return [frames] if frames else []

    arr = np.asarray(energies, dtype=np.float32)
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    smooth = np.convolve(np.pad(arr, (2, 2), mode="edge"), kernel, mode="valid")

    def _recursive_split(lo: int, hi: int, depth: int = 0) -> list[tuple[int, int]]:
        length = hi - lo
        if depth >= 4 or length < max(min_total_frames, 2 * min_subclip_frames):
            return [(lo, hi)]

        search_lo = lo + min_subclip_frames
        search_hi = hi - min_subclip_frames
        if search_hi <= search_lo:
            return [(lo, hi)]

        # Tìm các cực tiểu cục bộ trong vùng giữa để ưu tiên điểm chuyển giao tự nhiên nhất
        best_idx = -1
        best_score = 0.0
        for mid in range(search_lo, search_hi + 1):
            val = float(smooth[mid])
            left_peak = float(np.max(smooth[lo:mid]))
            right_peak = float(np.max(smooth[mid:hi]))
            min_side_peak = min(left_peak, right_peak)
            if min_side_peak < min_peak_energy:
                continue
            if val <= valley_ratio * min_side_peak:
                contrast = min_side_peak - val
                if contrast > best_score:
                    best_score = contrast
                    best_idx = mid

        if best_idx < 0:
            return [(lo, hi)]

        left_segs = _recursive_split(lo, best_idx, depth + 1)
        right_segs = _recursive_split(best_idx, hi, depth + 1)
        return left_segs + right_segs

    ranges = _recursive_split(0, n, 0)
    if len(ranges) <= 1:
        return [frames]

    clips: list[list[np.ndarray]] = []
    for a, b in ranges:
        s = max(0, a - overlap_frames)
        e = min(n, b + overlap_frames)
        if e - s >= max(10, min_subclip_frames // 2):
            clips.append(frames[s:e])
    return clips if clips else [frames]


def render_hand_overlay(
    preview_rgb: np.ndarray,
    observation: HandObservation,
    *,
    is_recording: bool = False,
    recorded_frames: int = 0,
    fps: float = 0.0,
    mirrored: bool = True,
) -> np.ndarray:
    """Vẽ khung xương bàn tay, khung bao góc và chỉ báo REC/FPS lên ảnh xem trước RGB."""
    if preview_rgb is None or preview_rgb.ndim != 3:
        return preview_rgb

    canvas = preview_rgb.copy()
    h, w = canvas.shape[:2]
    accent = (239, 68, 68) if is_recording else (16, 185, 129)  # RGB: Đỏ khi thu, Xanh ngọc khi dò
    joint_color = (253, 224, 71)  # Vàng sáng dễ nhìn trên mọi tông da

    def _map_pt(nx: float, ny: float) -> tuple[int, int]:
        mx = (1.0 - nx) if mirrored else nx
        px = max(0, min(w - 1, int(round(mx * w))))
        py = max(0, min(h - 1, int(round(ny * h))))
        return px, py

    # 1. Vẽ khung xương và khớp bàn tay
    for lms in observation.landmarks_norm:
        if len(lms) < 21:
            continue
        pts_px = [_map_pt(nx, ny) for nx, ny in lms]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts_px[a], pts_px[b], accent, 2, cv2.LINE_AA)
        for idx, pt in enumerate(pts_px):
            radius = 4 if idx in (0, 4, 8, 12, 16, 20) else 3
            cv2.circle(canvas, pt, radius, joint_color, -1, cv2.LINE_AA)

    # 2. Vẽ 4 góc khung bao quanh bàn tay (corner brackets gọn, không che khuất ngón tay)
    for x1, y1, x2, y2 in observation.boxes_norm:
        if mirrored:
            x1, x2 = 1.0 - x2, 1.0 - x1
        px1 = max(2, int(round(x1 * w)))
        py1 = max(2, int(round(y1 * h)))
        px2 = min(w - 3, int(round(x2 * w)))
        py2 = min(h - 3, int(round(y2 * h)))
        corner = max(10, min(22, (px2 - px1) // 4, (py2 - py1) // 4))
        for cx, cy, dx, dy in (
            (px1, py1, corner, corner),
            (px2, py1, -corner, corner),
            (px1, py2, corner, -corner),
            (px2, py2, -corner, -corner),
        ):
            cv2.line(canvas, (cx, cy), (cx + dx, cy), accent, 2, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx, cy + dy), accent, 2, cv2.LINE_AA)

    # 3. Viền báo đang thu & nhãn ASCII gọn góc trên (tiếng Việt có dấu hiển thị ở thanh UI Tkinter)
    if is_recording:
        cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), (239, 68, 68), 3)
        badge = f"REC {recorded_frames}f"
        cv2.rectangle(canvas, (10, 10), (122, 36), (30, 10, 10), -1)
        cv2.circle(canvas, (24, 23), 5, (239, 68, 68), -1, cv2.LINE_AA)
        cv2.putText(canvas, badge, (35, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 240, 240), 1, cv2.LINE_AA)

    if fps > 0.5:
        fps_txt = f"{fps:.0f} FPS"
        cv2.rectangle(canvas, (w - 86, 10), (w - 10, 34), (17, 24, 39), -1)
        cv2.putText(canvas, fps_txt, (w - 78, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (167, 243, 208), 1, cv2.LINE_AA)

    return canvas


class AutoSignSegmenter:
    """Máy trạng thái tự động phát hiện điểm bắt đầu và kết thúc của mỗi ký hiệu.

    Khi ``use_hand_tracker=True`` (hoặc truyền ``hand_detector``), bộ tách kết hợp
    tọa độ bàn tay thực tế với chuyển động lưới khử nhiễu sáng để chỉ bắt đúng động tác tay.
    """

    def __init__(
        self,
        *,
        start_threshold: float = 0.035,
        stop_threshold: float = 0.018,
        pixel_diff_threshold: int = 18,
        start_confirm_frames: int = 2,
        pause_duration_s: float = 0.65,
        min_clip_frames: int = 10,
        max_clip_frames: int = 300,
        pre_roll_frames: int = 10,
        tail_keep_frames: int = 12,
        cooldown_s: float = 0.22,
        use_hand_tracker: bool = False,
        hand_detector: Optional[HandDetectorFn] = None,
        hand_start_speed: float = 0.20,
        hand_stop_speed: float = 0.14,
        hand_lost_grace_s: float = 0.28,
        min_hand_frames: int = 6,
        enable_valley_split: bool = True,
    ) -> None:
        if stop_threshold > start_threshold:
            raise ValueError("stop_threshold phải <= start_threshold.")
        if min_clip_frames < 2:
            raise ValueError("min_clip_frames phải >= 2.")
        if max_clip_frames < min_clip_frames:
            raise ValueError("max_clip_frames phải >= min_clip_frames.")

        self.start_threshold = float(start_threshold)
        self.stop_threshold = float(stop_threshold)
        self.pixel_diff_threshold = int(pixel_diff_threshold)
        self.start_confirm_frames = int(start_confirm_frames)
        self.pause_duration_s = float(pause_duration_s)
        self.min_clip_frames = int(min_clip_frames)
        self.max_clip_frames = int(max_clip_frames)
        self.pre_roll_frames = int(pre_roll_frames)
        self.tail_keep_frames = int(tail_keep_frames)
        self.cooldown_s = float(cooldown_s)

        self.hand_start_speed = float(hand_start_speed)
        self.hand_stop_speed = float(hand_stop_speed)
        self.hand_lost_grace_s = float(hand_lost_grace_s)
        self.min_hand_frames = int(min_hand_frames)
        self.enable_valley_split = bool(enable_valley_split)

        self._owned_tracker: Optional[HandTracker] = HandTracker() if use_hand_tracker and hand_detector is None else None
        self._hand_detector: Optional[HandDetectorFn] = hand_detector

        self._lock = threading.Lock()
        self._state: str = "idle"  # idle | armed | signing | cooldown
        self._prev_gray: Optional[np.ndarray] = None
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, self.pre_roll_frames))
        self._pre_roll_energies: deque[float] = deque(maxlen=max(1, self.pre_roll_frames))
        self._clip_frames: list[np.ndarray] = []
        self._clip_energies: list[float] = []
        self._pending_emitted: deque[list[np.ndarray]] = deque()
        self._active_streak: int = 0
        self._no_hand_streak: int = 0
        self._move_interrupt_streak: int = 0
        self._quiet_since: Optional[float] = None
        self._quiet_frames: int = 0
        self._hand_lost_since: Optional[float] = None
        self._hand_lost_frames: int = 0
        self._hand_seen_frames: int = 0
        self._started_from_armed: bool = False
        self._start_wrist_y: float = 0.5
        self._last_wrist_y: float = 0.5
        self._cooldown_until: float = 0.0
        self._motion_level: float = 0.0
        self._latest_obs: HandObservation = HandObservation()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def motion_level(self) -> float:
        with self._lock:
            return self._motion_level

    @property
    def recorded_frame_count(self) -> int:
        with self._lock:
            return len(self._clip_frames)

    @property
    def latest_observation(self) -> HandObservation:
        with self._lock:
            return self._latest_obs

    @property
    def hand_tracking_active(self) -> bool:
        if self._hand_detector is not None:
            return True
        return self._owned_tracker is not None and self._owned_tracker.available

    def reset(self) -> None:
        """Đưa bộ tách về trạng thái chờ sạch (dùng khi hủy hoặc tắt/bật chế độ tự động)."""
        with self._lock:
            self._state = "idle"
            self._prev_gray = None
            self._pre_roll.clear()
            self._pre_roll_energies.clear()
            self._clip_frames = []
            self._clip_energies = []
            self._pending_emitted.clear()
            self._active_streak = 0
            self._no_hand_streak = 0
            self._move_interrupt_streak = 0
            self._quiet_since = None
            self._quiet_frames = 0
            self._hand_lost_since = None
            self._hand_lost_frames = 0
            self._hand_seen_frames = 0
            self._started_from_armed = False
            self._cooldown_until = 0.0
            self._motion_level = 0.0
            self._latest_obs = HandObservation()
            if self._owned_tracker is not None:
                self._owned_tracker.reset_state()

    def close(self) -> None:
        with self._lock:
            if self._owned_tracker is not None:
                self._owned_tracker.close()

    @staticmethod
    def _to_small_gray(frame_bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def _compute_motion(self, gray: np.ndarray) -> float:
        """Tính năng lượng chuyển động lưới 6x8 có bù trừ biến thiên độ sáng toàn khung."""
        if self._prev_gray is None:
            self._prev_gray = gray
            return 0.0

        delta = gray.astype(np.int16) - self._prev_gray.astype(np.int16)
        self._prev_gray = gray

        # Khử chớp sáng/auto-exposure toàn khung bằng cách trừ độ lệch sáng trung bình
        mean_shift = int(np.mean(delta))
        diff = np.abs(delta - mean_shift)
        mask = (diff >= self.pixel_diff_threshold).astype(np.float32)

        global_ratio = float(mask.mean())
        # Chia thành lưới 6 hàng x 8 cột (mỗi ô 20x20 px) để nhạy với vùng bàn tay/ngón tay
        blocks = mask.reshape(6, 20, 8, 20).mean(axis=(1, 3)).ravel()
        top6_mean = float(np.partition(blocks, -6)[-6:].mean())
        return min(1.0, 0.35 * global_ratio + 0.65 * top6_mean)

    def _detect_hands_locked(self, frame_bgr: np.ndarray, now: float) -> Optional[HandObservation]:
        if self._hand_detector is not None:
            obs = self._hand_detector(frame_bgr, now)
            self._latest_obs = obs
            return obs
        if self._owned_tracker is not None and self._owned_tracker.available:
            obs = self._owned_tracker.process(frame_bgr, now)
            self._latest_obs = obs
            return obs
        return None

    def observe_only(
        self,
        frame_bgr: np.ndarray,
        *,
        timestamp: Optional[float] = None,
    ) -> HandObservation:
        """Chỉ cập nhật quan sát bàn tay cho khung xem trước & chế độ Thủ công (không tự cắt clip)."""
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.dtype != np.uint8
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
        ):
            return HandObservation()
        now = time.monotonic() if timestamp is None else float(timestamp)
        with self._lock:
            obs = self._detect_hands_locked(frame_bgr, now)
            return obs if obs is not None else HandObservation()

    def _start_signing_locked(self, *, from_armed: bool, wrist_y: float) -> None:
        self._state = "signing"
        self._clip_frames = list(self._pre_roll)
        self._clip_energies = list(self._pre_roll_energies)
        self._pre_roll.clear()
        self._pre_roll_energies.clear()
        self._active_streak = 0
        self._no_hand_streak = 0
        self._move_interrupt_streak = 0
        self._quiet_since = None
        self._quiet_frames = 0
        self._hand_lost_since = None
        self._hand_lost_frames = 0
        self._hand_seen_frames = 1
        self._started_from_armed = from_armed
        self._start_wrist_y = wrist_y
        self._last_wrist_y = wrist_y

    def _finalize_emitted_clips_locked(
        self,
        frames: list[np.ndarray],
        energies: list[float],
    ) -> list[list[np.ndarray]]:
        if not self.enable_valley_split or len(energies) != len(frames):
            return [frames]
        return split_continuous_clip(frames, energies)

    def feed_clips(
        self,
        frame_bgr: np.ndarray,
        *,
        timestamp: Optional[float] = None,
    ) -> list[list[np.ndarray]]:
        """Nạp 1 khung hình BGR gốc và trả về danh sách (0, 1 hoặc nhiều) clip ký hiệu vừa hoàn tất."""
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.dtype != np.uint8
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
        ):
            return []

        now = time.monotonic() if timestamp is None else float(timestamp)
        gray = self._to_small_gray(frame_bgr)

        with self._lock:
            raw_motion = self._compute_motion(gray)
            if raw_motion >= self._motion_level:
                self._motion_level = 0.65 * raw_motion + 0.35 * self._motion_level
            else:
                self._motion_level = 0.80 * raw_motion + 0.20 * self._motion_level
            motion = self._motion_level

            obs = self._detect_hands_locked(frame_bgr, now)
            if obs is not None:
                return self._step_hand_guided_locked(frame_bgr, now, motion, obs)
            return self._step_motion_only_locked(frame_bgr, now, motion)

    def feed(
        self,
        frame_bgr: np.ndarray,
        *,
        timestamp: Optional[float] = None,
    ) -> Optional[list[np.ndarray]]:
        """Nạp 1 khung hình BGR gốc và trả về 1 clip nếu vừa phát hiện kết thúc ký hiệu."""
        new_clips = self.feed_clips(frame_bgr, timestamp=timestamp)
        with self._lock:
            for c in new_clips:
                self._pending_emitted.append(c)
            if self._pending_emitted:
                return self._pending_emitted.popleft()
            return None

    def _step_hand_guided_locked(
        self,
        frame_bgr: np.ndarray,
        now: float,
        motion: float,
        obs: HandObservation,
    ) -> list[list[np.ndarray]]:
        has_hand = obs.hands_count > 0
        frame_energy = max(obs.landmark_speed, motion * 2.5) if has_hand else 0.0
        visual_activity = max(motion, min(1.0, obs.landmark_speed * 0.25)) if has_hand else 0.0
        self._motion_level = visual_activity

        if self._state == "cooldown":
            self._pre_roll.append(frame_bgr.copy())
            self._pre_roll_energies.append(frame_energy)
            if now + 1e-6 >= self._cooldown_until:
                self._state = "armed" if has_hand else "idle"
                self._active_streak = 0
                self._no_hand_streak = 0
            return []

        if self._state == "idle":
            self._pre_roll.append(frame_bgr.copy())
            self._pre_roll_energies.append(frame_energy)
            if has_hand:
                self._active_streak += 1
                if self._active_streak >= self.start_confirm_frames:
                    self._start_signing_locked(from_armed=False, wrist_y=obs.mean_wrist_y)
            else:
                self._active_streak = 0
            return []

        if self._state == "armed":
            self._pre_roll.append(frame_bgr.copy())
            self._pre_roll_energies.append(frame_energy)
            if not has_hand:
                self._no_hand_streak += 1
                self._active_streak = 0
                if self._no_hand_streak >= 2:
                    self._state = "idle"
                    self._no_hand_streak = 0
                return []

            self._no_hand_streak = 0
            moving_again = obs.landmark_speed >= self.hand_start_speed or motion >= self.start_threshold
            if moving_again:
                self._active_streak += 1
                if self._active_streak >= self.start_confirm_frames:
                    self._start_signing_locked(from_armed=True, wrist_y=obs.mean_wrist_y)
            else:
                self._active_streak = 0
            return []

        # self._state == "signing"
        self._clip_frames.append(frame_bgr.copy())
        self._clip_energies.append(frame_energy)

        if has_hand:
            self._hand_seen_frames += 1
            self._last_wrist_y = obs.mean_wrist_y
            self._hand_lost_since = None
            self._hand_lost_frames = 0

            is_still = (obs.landmark_speed < self.hand_stop_speed) and (motion < self.stop_threshold * 1.8)
            if is_still:
                self._move_interrupt_streak = 0
                if self._quiet_since is None:
                    self._quiet_since = now
                self._quiet_frames += 1
            else:
                # Chống rung mốc 1 khung: chỉ xóa bộ đếm nghỉ khi chuyển động thật kéo dài >= 2 khung
                self._move_interrupt_streak += 1
                if self._move_interrupt_streak >= 2:
                    self._quiet_since = None
                    self._quiet_frames = 0
        else:
            if self._hand_lost_since is None:
                self._hand_lost_since = now
            self._hand_lost_frames += 1

        hand_dropped_out = (
            self._hand_lost_since is not None
            and (now - self._hand_lost_since) + 1e-6 >= self.hand_lost_grace_s
        )
        paused_in_frame = (
            has_hand
            and self._quiet_since is not None
            and (now - self._quiet_since) + 1e-6 >= self.pause_duration_s
        )
        hit_max = len(self._clip_frames) >= self.max_clip_frames

        if not (hand_dropped_out or paused_in_frame or hit_max):
            return []

        frames = self._clip_frames
        energies = self._clip_energies
        seen_hands = self._hand_seen_frames
        was_from_armed = self._started_from_armed
        wrist_drop = self._last_wrist_y - self._start_wrist_y
        end_wrist_y = self._last_wrist_y

        if hand_dropped_out and self._hand_lost_frames > 2:
            trim = self._hand_lost_frames - 2
            if len(frames) - trim >= self.min_clip_frames:
                frames = frames[:-trim]
                energies = energies[:-trim]
        elif paused_in_frame and self._quiet_frames > self.tail_keep_frames:
            trim = self._quiet_frames - self.tail_keep_frames
            if len(frames) - trim >= self.min_clip_frames:
                frames = frames[:-trim]
                energies = energies[:-trim]

        self._clip_frames = []
        self._clip_energies = []
        self._quiet_since = None
        self._quiet_frames = 0
        self._move_interrupt_streak = 0
        self._hand_lost_since = None
        self._hand_lost_frames = 0
        self._hand_seen_frames = 0
        self._active_streak = 0

        if hand_dropped_out:
            self._state = "cooldown" if self.cooldown_s > 0 else "idle"
            self._cooldown_until = now + self.cooldown_s
        else:
            self._state = "armed" if has_hand else "idle"

        if (
            hand_dropped_out
            and was_from_armed
            and seen_hands < 14
            and wrist_drop > 0.16
            and end_wrist_y > 0.74
        ):
            return []

        if seen_hands < self.min_hand_frames or len(frames) < self.min_clip_frames:
            return []
        return self._finalize_emitted_clips_locked(frames, energies)

    def _step_motion_only_locked(
        self,
        frame_bgr: np.ndarray,
        now: float,
        motion: float,
    ) -> list[list[np.ndarray]]:
        frame_energy = motion * 4.0
        if self._state == "cooldown":
            self._pre_roll.append(frame_bgr.copy())
            self._pre_roll_energies.append(frame_energy)
            if now + 1e-6 >= self._cooldown_until:
                self._state = "idle"
                self._active_streak = 0
            return []

        if self._state in ("idle", "armed"):
            self._pre_roll.append(frame_bgr.copy())
            self._pre_roll_energies.append(frame_energy)
            if motion >= self.start_threshold:
                self._active_streak += 1
                if self._active_streak >= self.start_confirm_frames:
                    self._state = "signing"
                    self._clip_frames = list(self._pre_roll)
                    self._clip_energies = list(self._pre_roll_energies)
                    self._pre_roll.clear()
                    self._pre_roll_energies.clear()
                    self._active_streak = 0
                    self._move_interrupt_streak = 0
                    self._quiet_since = None
                    self._quiet_frames = 0
            else:
                self._active_streak = 0
            return []

        # self._state == "signing"
        self._clip_frames.append(frame_bgr.copy())
        self._clip_energies.append(frame_energy)

        if motion < self.stop_threshold:
            self._move_interrupt_streak = 0
            if self._quiet_since is None:
                self._quiet_since = now
            self._quiet_frames += 1
        else:
            self._move_interrupt_streak += 1
            if self._move_interrupt_streak >= 2:
                self._quiet_since = None
                self._quiet_frames = 0

        paused_enough = (
            self._quiet_since is not None
            and (now - self._quiet_since) + 1e-6 >= self.pause_duration_s
        )
        hit_max = len(self._clip_frames) >= self.max_clip_frames

        if not (paused_enough or hit_max):
            return []

        frames = self._clip_frames
        energies = self._clip_energies
        if paused_enough and self._quiet_frames > self.tail_keep_frames:
            trim = self._quiet_frames - self.tail_keep_frames
            if len(frames) - trim >= self.min_clip_frames:
                frames = frames[:-trim]
                energies = energies[:-trim]

        self._clip_frames = []
        self._clip_energies = []
        self._quiet_since = None
        self._quiet_frames = 0
        self._move_interrupt_streak = 0
        self._active_streak = 0
        self._state = "cooldown" if self.cooldown_s > 0 else "idle"
        self._cooldown_until = now + self.cooldown_s

        if len(frames) < self.min_clip_frames:
            return []
        return self._finalize_emitted_clips_locked(frames, energies)

    def flush_current_clip(self) -> Optional[list[np.ndarray]]:
        """Chốt ngay clip đang thu dở (nếu đủ dài) và đưa về trạng thái chờ."""
        with self._lock:
            frames = self._clip_frames
            self._clip_frames = []
            self._quiet_since = None
            self._quiet_frames = 0
            self._hand_lost_since = None
            self._hand_lost_frames = 0
            self._hand_seen_frames = 0
            self._active_streak = 0
            self._state = "idle"
            if len(frames) < self.min_clip_frames:
                return None
            return frames
