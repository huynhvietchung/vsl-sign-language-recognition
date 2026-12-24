"""Giao diện desktop nhận diện ký hiệu VSL (Phần việc của Khoa + nâng cấp ghép câu liên tục).

Đáp ứng đầy đủ yêu cầu trong KE_HOACH_CAI_TIEN_VSL.md và mở rộng nhận diện nhiều ký hiệu:
- Khung xem webcam, chọn/mở lại camera, chuyển chế độ Tự động (liên tục) / Thủ công.
- Dòng trạng thái + thanh báo mức chuyển động / số clip đang chờ suy luận khi ở chế độ Tự động.
- Danh sách tối đa 5 gợi ý cho ký hiệu vừa nhận diện (bấm để đổi nhanh từ vừa thêm vào câu).
- Khu vực ghép câu hoàn chỉnh: tự động nối từ nhận diện được, sửa tay trực tiếp, Xóa từ cuối,
  Xóa câu, Hoàn thiện câu (AI / offline) và nút "Đọc cả câu".
- Tách logic trạng thái (UIStateModel) khỏi lớp hiển thị Tkinter (VSLWindow) để kiểm thử
  được toàn bộ luồng giao diện độc lập với màn hình/camera/mô hình.
- Hỗ trợ màn hình thử độc lập bằng 3 kết quả mẫu:
      python ui.py --mock
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from sentence import complete_vsl_sentence_offline, split_vsl_glosses

# 3 kết quả mẫu chuẩn từ KE_HOACH_CAI_TIEN_VSL.md dùng cho màn hình thử độc lập
MOCK_RESULTS: dict[str, dict[str, Any]] = {
    "ok": {"status": "ok", "suggestions": [("xin chào", 0.62), ("cảm ơn", 0.21), ("tạm biệt", 0.09)]},
    "uncertain": {"status": "uncertain", "suggestions": []},
    "invalid_clip": {"status": "invalid_clip", "suggestions": []},
}


@dataclass
class UIStateModel:
    """Máy trạng thái thuần Python quản lý dữ liệu và quyền bật/tắt nút trên giao diện."""

    phase: str = "ready"  # camera_error | ready | recording | processing | result
    status_text: str = "Sẵn sàng. Nhấn Bắt đầu để thực hiện ký hiệu."
    audio_status_text: str = "Âm thanh: Sẵn sàng."
    technical_error: Optional[str] = None
    current_turn_id: Optional[str] = None
    recorded_frames: int = 0
    suggestions: list[tuple[str, float]] = field(default_factory=list)
    selected_text: str = ""
    last_latency_s: Optional[float] = None
    confirmed_turns: set[str] = field(default_factory=set)

    # Trạng thái mở rộng cho chế độ tự động liên tục & ghép câu
    auto_mode: bool = False
    auto_state: str = "idle"  # idle | armed | signing | cooldown
    motion_level: float = 0.0
    pending_inferences: int = 0
    detected_hands: int = 0
    capture_fps: float = 0.0
    lighting_code: str = "ok"
    lighting_warning: str = ""
    sentence_words: list[str] = field(default_factory=list)
    sentence_text: str = ""
    last_word_appended: bool = False
    sentence_revision: int = 0
    polishing: bool = False
    auto_speak_sentence: bool = True
    sentence_finalized: bool = False
    manual_sentence_override: bool = False

    @property
    def gloss_chain_text(self) -> str:
        if not self.sentence_words:
            return "Chưa có ký hiệu nào trong câu."
        return " → ".join(self.sentence_words)

    def _sync_sentence_from_words(self) -> None:
        self.manual_sentence_override = False
        self.sentence_finalized = False
        if not self.sentence_words:
            self.sentence_text = ""
        else:
            self.sentence_text = complete_vsl_sentence_offline(self.sentence_words)
        self.sentence_revision += 1

    def set_auto_mode(self, enabled: bool) -> None:
        self.auto_mode = bool(enabled)
        self.auto_state = "idle"
        self.motion_level = 0.0
        self.recorded_frames = 0
        if self.phase != "camera_error":
            self.phase = "ready"
            if self.auto_mode:
                self.status_text = "Chế độ Tự động: Hãy giơ tay ký, dừng nghỉ ~1 giây sau mỗi từ để tự nối vào câu."
            else:
                self.status_text = "Chế độ Thủ công: Nhấn Bắt đầu (Space) để thu từng ký hiệu."

    def update_capture_telemetry(
        self,
        *,
        hands_count: int = 0,
        fps: float = 0.0,
        lighting_code: str = "ok",
        lighting_warning: str = "",
    ) -> None:
        self.detected_hands = max(0, int(hands_count))
        self.capture_fps = max(0.0, float(fps))
        self.lighting_code = lighting_code or "ok"
        self.lighting_warning = lighting_warning or ""

    def update_auto_status(
        self,
        auto_state: str,
        *,
        recorded_frames: int = 0,
        motion_level: float = 0.0,
        pending_inferences: int = 0,
    ) -> None:
        self.auto_state = auto_state
        self.motion_level = max(0.0, min(1.0, float(motion_level)))
        self.pending_inferences = max(0, int(pending_inferences))
        if not self.auto_mode or self.phase == "camera_error" or self.polishing:
            return
        if auto_state == "signing":
            self.recorded_frames = recorded_frames
            queue_note = f" | Đang chờ dịch: {self.pending_inferences}" if self.pending_inferences else ""
            self.status_text = f"Tự động thu ký hiệu ({recorded_frames} khung)... Dừng tay ~0.9s hoặc hạ tay để chốt từ{queue_note}"
        elif self.pending_inferences > 0:
            self.status_text = f"Đang nhận diện ({self.pending_inferences} ký hiệu đang xử lý)... Bạn có thể tiếp tục ký."
        elif auto_state == "armed":
            self.status_text = "Đã chốt từ vừa rồi. Cử động tay tiếp để ký từ kế tiếp, hoặc hạ tay nghỉ."
        elif auto_state == "cooldown":
            self.status_text = "Đã chốt ký hiệu. Chuẩn bị cho ký hiệu tiếp theo..."

    def set_ready(self, message: str = "Sẵn sàng. Nhấn Bắt đầu để thực hiện ký hiệu.") -> None:
        self.phase = "ready"
        self.status_text = message
        self.technical_error = None
        self.recorded_frames = 0

    def set_recording(self, turn_id: str, frame_count: int = 0) -> None:
        self.phase = "recording"
        self.current_turn_id = turn_id
        self.recorded_frames = frame_count
        self.suggestions = []
        self.selected_text = ""
        self.last_word_appended = False
        self.technical_error = None
        self.status_text = f"Đang thu ký hiệu ({frame_count} khung hình)..."

    def update_recorded_frames(self, frame_count: int) -> None:
        if self.phase == "recording":
            self.recorded_frames = frame_count
            self.status_text = f"Đang thu ký hiệu ({frame_count} khung hình)..."

    def set_processing(self, turn_id: str) -> None:
        self.phase = "processing"
        self.current_turn_id = turn_id
        self.suggestions = []
        self.selected_text = ""
        self.last_word_appended = False
        self.status_text = "Đang nhận diện..."

    def append_word(self, word: str) -> None:
        clean = (word or "").strip()
        if not clean:
            return
        # Nếu câu trước đã chốt & tự động đọc xong, từ ký hiệu mới sẽ tự mở đầu câu mới
        if self.sentence_finalized:
            self.sentence_words = []
            self.sentence_text = ""
            self.manual_sentence_override = False
            self.sentence_finalized = False

        # Bỏ qua nếu cùng 1 từ bị nhận đúp liên tiếp ngay sát nhau
        if not self.manual_sentence_override and self.sentence_words and self.sentence_words[-1].lower() == clean.lower():
            self.last_word_appended = True
            return

        if self.manual_sentence_override and self.sentence_text.strip():
            base = self.sentence_text.strip().rstrip(".…")
            self.sentence_words = split_vsl_glosses(base) + [clean]
        else:
            self.sentence_words.append(clean)
        self.last_word_appended = True
        self._sync_sentence_from_words()

    def apply_result(
        self,
        turn_id: str,
        result: dict[str, Any],
        *,
        latency_s: Optional[float] = None,
        auto_append: bool = True,
    ) -> bool:
        """Cập nhật kết quả từ infer.py. Bỏ qua nếu turn_id không còn khớp lượt hiện tại (chế độ thủ công)."""
        if not self.auto_mode and self.current_turn_id is not None and turn_id != self.current_turn_id:
            return False

        self.current_turn_id = turn_id
        self.last_latency_s = latency_s
        status = result.get("status", "invalid_clip")
        raw_suggestions = list(result.get("suggestions") or [])

        if status == "ok" and raw_suggestions:
            self.phase = "result"
            self.suggestions = [(str(w), float(s)) for w, s in raw_suggestions[:5]]
            self.selected_text = self.suggestions[0][0]
            if auto_append:
                self.append_word(self.selected_text)
            else:
                self.last_word_appended = False
            latency_str = f" ({latency_s:.2f}s)" if latency_s is not None else ""
            self.status_text = (
                f"Đã bắt từ “{self.selected_text}”{latency_str} → Câu: “{self.sentence_text}”"
            )
        elif status == "uncertain":
            self.phase = "ready"
            self.suggestions = []
            self.selected_text = ""
            self.last_word_appended = False
            self.status_text = "Chưa đủ tin cậy — mời bạn ký lại (câu đã ghép vẫn được giữ nguyên)."
        else:
            self.phase = "ready"
            self.suggestions = []
            self.selected_text = ""
            self.last_word_appended = False
            self.status_text = "Lượt thu không hợp lệ — hãy kiểm tra khung hình (thấy rõ tay) và thu lại."
        return True

    def select_suggestion(self, index: int) -> Optional[str]:
        """Chọn 1 gợi ý trong Top-5; nếu từ gần nhất vừa tự nối vào câu thì đổi trực tiếp từ cuối."""
        if 0 <= index < len(self.suggestions):
            picked = self.suggestions[index][0]
            self.selected_text = picked
            if self.last_word_appended and self.sentence_words:
                self.sentence_words[-1] = picked
                self._sync_sentence_from_words()
            return self.selected_text
        return None

    def set_selected_text(self, text: str) -> None:
        self.selected_text = text

    def clear_selection(self) -> None:
        self.selected_text = ""

    def set_sentence_text(self, text: str) -> None:
        if text == self.sentence_text:
            return
        self.sentence_text = text
        self.last_word_appended = False
        self.sentence_finalized = False
        self.manual_sentence_override = True
        cleaned = text.strip()
        self.sentence_words = split_vsl_glosses(cleaned) if cleaned else []
        self.sentence_revision += 1

    def undo_last_word(self) -> Optional[str]:
        """Xóa từ/cụm từ VSL cuối cùng trong câu đang ghép."""
        if not self.manual_sentence_override and self.sentence_words:
            removed = self.sentence_words.pop()
            self.last_word_appended = False
            self._sync_sentence_from_words()
            self.status_text = f"Đã xóa từ cuối: “{removed}”."
            return removed

        glosses = split_vsl_glosses(self.sentence_text)
        if not glosses:
            return None
        removed = glosses.pop()
        self.sentence_words = glosses
        self.last_word_appended = False
        self._sync_sentence_from_words()
        self.status_text = f"Đã xóa từ cuối: “{removed}”."
        return removed

    def clear_sentence(self) -> None:
        """Xóa toàn bộ câu để bắt đầu câu mới."""
        self.sentence_words = []
        self.sentence_text = ""
        self.last_word_appended = False
        self.sentence_finalized = False
        self.manual_sentence_override = False
        self.sentence_revision += 1
        if self.phase != "camera_error":
            self.status_text = "Đã xóa câu. Sẵn sàng ghép câu mới."

    def set_polishing(self, active: bool) -> None:
        self.polishing = bool(active)
        if active:
            self.status_text = "Đang hoàn thiện ngữ pháp câu nói..."

    def apply_polished_sentence(self, text: str, message: str) -> None:
        self.polishing = False
        clean = (text or "").strip()
        if clean:
            self.sentence_text = clean
            self.last_word_appended = False
            self.manual_sentence_override = True
            self.sentence_revision += 1
        self.status_text = message

    def request_resign(self) -> None:
        """Xóa lựa chọn của lượt hiện tại và quay về trạng thái sẵn sàng ký lại."""
        self.suggestions = []
        self.selected_text = ""
        self.current_turn_id = None
        self.last_word_appended = False
        if self.phase != "camera_error":
            self.phase = "ready"
            self.status_text = "Đã xóa kết quả lượt vừa rồi. Nhấn Bắt đầu để ký lại."

    def set_camera_error(self, message: str) -> None:
        self.phase = "camera_error"
        self.suggestions = []
        self.selected_text = ""
        self.last_word_appended = False
        self.technical_error = message
        self.status_text = "Lỗi camera — hãy kiểm tra thiết bị và nhấn Mở lại camera."

    def set_model_error(self, message: str) -> None:
        self.phase = "ready"
        self.suggestions = []
        self.selected_text = ""
        self.last_word_appended = False
        self.technical_error = message
        self.status_text = "Lỗi kỹ thuật ở mô hình nhận diện (xem thông báo bên dưới)."

    def set_audio_status(self, message: str, *, is_error: bool = False) -> None:
        prefix = "Âm thanh (lỗi): " if is_error else "Âm thanh: "
        self.audio_status_text = f"{prefix}{message}"

    # Quy tắc bật/tắt nút bấm theo KE_HOACH_CAI_TIEN_VSL.md + phần ghép câu
    @property
    def can_start(self) -> bool:
        return (not self.auto_mode) and self.phase in ("ready", "result")

    @property
    def can_finish(self) -> bool:
        return (not self.auto_mode) and self.phase == "recording"

    @property
    def can_cancel(self) -> bool:
        if self.auto_mode:
            return self.auto_state == "signing" or self.pending_inferences > 0
        return self.phase in ("recording", "processing")

    @property
    def can_resign(self) -> bool:
        return self.phase == "result" or bool(self.suggestions) or bool(self.selected_text.strip())

    @property
    def can_confirm(self) -> bool:
        if self.phase != "result":
            return False
        if not self.selected_text.strip():
            return False
        if self.current_turn_id is not None and self.current_turn_id in self.confirmed_turns:
            return False
        return True

    def confirm(self) -> Optional[tuple[str, str]]:
        """Xác nhận đọc 1 từ của lượt hiện tại (giữ tương thích giao ước cũ)."""
        if not self.can_confirm:
            return None
        turn_id = self.current_turn_id or "manual-turn"
        text = self.selected_text.strip()
        self.confirmed_turns.add(turn_id)
        self.status_text = f"Đã xác nhận đọc: “{text}”."
        return turn_id, text

    @property
    def can_undo_word(self) -> bool:
        return (not self.polishing) and bool(self.sentence_text.strip())

    @property
    def can_clear_sentence(self) -> bool:
        return (not self.polishing) and bool(self.sentence_text.strip())

    @property
    def can_polish_sentence(self) -> bool:
        return (not self.polishing) and bool(self.sentence_text.strip())

    @property
    def can_confirm_sentence(self) -> bool:
        if self.polishing or not self.sentence_text.strip():
            return False
        rev_key = f"sentence-{self.sentence_revision}"
        return rev_key not in self.confirmed_turns

    def confirm_sentence(self, *, mark_finalized: bool = False) -> Optional[tuple[str, str]]:
        """Xác nhận đọc toàn bộ câu đang ghép (chống bấm đúp trên cùng phiên bản câu)."""
        if not self.can_confirm_sentence:
            return None
        turn_id = f"sentence-{self.sentence_revision}"
        text = self.sentence_text.strip()
        self.confirmed_turns.add(turn_id)
        if mark_finalized:
            self.sentence_finalized = True
            self.status_text = f"Đã hoàn thiện & tự động đọc câu: “{text}”"
        else:
            self.status_text = f"Đang gửi đọc cả câu: “{text}”."
        return turn_id, text

    def replay_sentence(self) -> Optional[tuple[str, str]]:
        """Phát âm lại toàn bộ câu hiện tại bất kỳ lúc nào theo yêu cầu người dùng."""
        if self.polishing or not self.sentence_text.strip():
            return None
        self.sentence_revision += 1
        turn_id = f"replay-{self.sentence_revision}"
        text = self.sentence_text.strip()
        self.confirmed_turns.add(turn_id)
        self.status_text = f"Đang đọc lại cả câu: “{text}”."
        return turn_id, text


class VSLWindow:
    """Cửa sổ ứng dụng desktop Tkinter ghép webcam, tự động nhận diện liên tục và hoàn thiện câu."""

    def __init__(
        self,
        *,
        on_start: Optional[Callable[[], None]] = None,
        on_finish: Optional[Callable[[], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
        on_resign: Optional[Callable[[], None]] = None,
        on_confirm: Optional[Callable[[str, str], None]] = None,
        on_confirm_sentence: Optional[Callable[[str, str], None]] = None,
        on_polish_sentence: Optional[Callable[[str], None]] = None,
        on_toggle_auto: Optional[Callable[[bool], None]] = None,
        on_reopen_camera: Optional[Callable[[int], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
        camera_options: Optional[list[int]] = None,
        initial_auto_mode: bool = True,
        mock_mode: bool = False,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk

        self._tk = tk
        self._ttk = ttk
        self._Image = Image
        self._ImageTk = ImageTk

        self.model = UIStateModel()
        self.model.set_auto_mode(initial_auto_mode)

        self._on_start = on_start
        self._on_finish = on_finish
        self._on_cancel = on_cancel
        self._on_resign = on_resign
        self._on_confirm = on_confirm
        self._on_confirm_sentence = on_confirm_sentence or on_confirm
        self._on_polish_sentence = on_polish_sentence
        self._on_toggle_auto = on_toggle_auto
        self._on_reopen_camera = on_reopen_camera
        self._on_close = on_close
        self._mock_mode = mock_mode

        self.root = tk.Tk()
        self.root.title("VSL — Nhận diện Ngôn ngữ Ký hiệu Việt Nam (Nhóm 5)")
        self.root.geometry("1160x710")
        self.root.minsize(980, 620)
        self.root.configure(bg="#111827")

        self._photo_ref: Any = None
        self._suggestion_buttons: list[Any] = []
        self._updating_sentence = False

        self._build_layout(camera_options or [0])
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self._handle_close)
        self.refresh_ui()

    def _build_layout(self, camera_options: list[int]) -> None:
        tk = self._tk
        ttk = self._ttk

        container = tk.Frame(self.root, bg="#111827", padx=16, pady=14)
        container.pack(fill=tk.BOTH, expand=True)

        # ---- Cột trái: Webcam + Chế độ + Trạng thái + Điều khiển ----
        left = tk.Frame(container, bg="#111827")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 14))

        header_left = tk.Frame(left, bg="#111827")
        header_left.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            header_left,
            text="Khung xem webcam",
            font=("Segoe UI", 13, "bold"),
            fg="#F9FAFB",
            bg="#111827",
        ).pack(side=tk.LEFT)

        cam_bar = tk.Frame(header_left, bg="#111827")
        cam_bar.pack(side=tk.RIGHT)

        self._btn_mode = tk.Button(
            cam_bar,
            text="",
            command=self._handle_toggle_auto,
            bg="#059669",
            fg="white",
            activebackground="#047857",
            relief=tk.FLAT,
            padx=10,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        )
        self._btn_mode.pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(cam_bar, text="Camera:", fg="#D1D5DB", bg="#111827", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 6))
        self._cam_var = tk.StringVar(value=str(camera_options[0]))
        self._cam_combo = ttk.Combobox(
            cam_bar,
            textvariable=self._cam_var,
            values=[str(i) for i in camera_options],
            width=4,
            state="readonly",
        )
        self._cam_combo.pack(side=tk.LEFT, padx=(0, 6))
        self._btn_reopen = tk.Button(
            cam_bar,
            text="Mở lại camera",
            command=self._handle_reopen_camera,
            bg="#2563EB",
            fg="white",
            activebackground="#1D4ED8",
            relief=tk.FLAT,
            padx=10,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        )
        self._btn_reopen.pack(side=tk.LEFT)

        self._video_label = tk.Label(
            left,
            text="Chưa có tín hiệu webcam",
            fg="#9CA3AF",
            bg="#1F2937",
            width=72,
            height=24,
            font=("Segoe UI", 11),
        )
        self._video_label.pack(fill=tk.BOTH, expand=True)

        # Thanh chỉ báo bắt tay, ánh sáng & mức chuyển động dưới khung webcam
        self._auto_bar = tk.Frame(left, bg="#1F2937", padx=12, pady=6)
        self._auto_bar.pack(fill=tk.X, pady=(8, 0))
        self._auto_badge = tk.Label(
            self._auto_bar,
            text="● Chế độ Tự động: Đang chờ bàn tay...",
            anchor="w",
            fg="#34D399",
            bg="#1F2937",
            font=("Segoe UI", 9, "bold"),
        )
        self._auto_badge.pack(side=tk.LEFT)
        self._motion_bar = ttk.Progressbar(
            self._auto_bar,
            orient="horizontal",
            length=130,
            mode="determinate",
            maximum=100,
        )
        self._motion_bar.pack(side=tk.RIGHT)
        self._hand_badge = tk.Label(
            self._auto_bar,
            text="Tay: 0",
            fg="#9CA3AF",
            bg="#1F2937",
            font=("Segoe UI", 9, "bold"),
        )
        self._hand_badge.pack(side=tk.RIGHT, padx=(0, 10))

        self._lighting_label = tk.Label(
            left,
            text="",
            anchor="w",
            fg="#FCD34D",
            bg="#451A03",
            padx=12,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        )

        self._status_label = tk.Label(
            left,
            text="",
            anchor="w",
            justify=tk.LEFT,
            wraplength=640,
            fg="#E5E7EB",
            bg="#1F2937",
            padx=12,
            pady=8,
            font=("Segoe UI", 10, "bold"),
        )
        self._status_label.pack(fill=tk.X, pady=(8, 8))

        btn_row = tk.Frame(left, bg="#111827")
        btn_row.pack(fill=tk.X)

        self._btn_start = tk.Button(
            btn_row,
            text="Bắt đầu (Space)",
            command=self._handle_start,
            bg="#10B981",
            fg="white",
            disabledforeground="#6B7280",
            relief=tk.FLAT,
            padx=12,
            pady=10,
            font=("Segoe UI", 10, "bold"),
        )
        self._btn_start.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 6))

        self._btn_finish = tk.Button(
            btn_row,
            text="Kết thúc (Space)",
            command=self._handle_finish,
            bg="#EF4444",
            fg="white",
            disabledforeground="#6B7280",
            relief=tk.FLAT,
            padx=12,
            pady=10,
            font=("Segoe UI", 10, "bold"),
        )
        self._btn_finish.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 6))

        self._btn_cancel = tk.Button(
            btn_row,
            text="Hủy lượt (Esc)",
            command=self._handle_cancel,
            bg="#4B5563",
            fg="white",
            disabledforeground="#6B7280",
            relief=tk.FLAT,
            padx=12,
            pady=10,
            font=("Segoe UI", 10, "bold"),
        )
        self._btn_cancel.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 6))

        self._btn_resign = tk.Button(
            btn_row,
            text="Bỏ gợi ý",
            command=self._handle_resign,
            bg="#F59E0B",
            fg="#111827",
            disabledforeground="#6B7280",
            relief=tk.FLAT,
            padx=12,
            pady=10,
            font=("Segoe UI", 10, "bold"),
        )
        self._btn_resign.pack(side=tk.LEFT, expand=True, fill=tk.X)

        # ---- Cột phải: Top-5 từ gần nhất + Ghép & Hoàn thiện câu + Đọc cả câu ----
        right = tk.Frame(container, bg="#1F2937", width=410, padx=14, pady=14)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(
            right,
            text="Gợi ý ký hiệu vừa nhận diện (Top-5)",
            font=("Segoe UI", 11, "bold"),
            fg="#F9FAFB",
            bg="#1F2937",
        ).pack(anchor="w")
        tk.Label(
            right,
            text="Bấm chọn để đổi nhanh từ vừa thêm vào câu nếu bị nhầm:",
            font=("Segoe UI", 8),
            fg="#9CA3AF",
            bg="#1F2937",
        ).pack(anchor="w", pady=(0, 6))

        self._suggestions_frame = tk.Frame(right, bg="#1F2937")
        self._suggestions_frame.pack(fill=tk.X)
        for idx in range(5):
            btn = tk.Button(
                self._suggestions_frame,
                text=f"{idx + 1}. —",
                anchor="w",
                command=lambda i=idx: self._handle_pick_suggestion(i),
                bg="#374151",
                fg="#F9FAFB",
                activebackground="#4B5563",
                activeforeground="white",
                relief=tk.FLAT,
                padx=10,
                pady=6,
                font=("Segoe UI", 10),
            )
            btn.pack(fill=tk.X, pady=2)
            self._suggestion_buttons.append(btn)

        tk.Label(
            right,
            text="Các từ ký hiệu đã bắt:",
            font=("Segoe UI", 9, "bold"),
            fg="#9CA3AF",
            bg="#1F2937",
        ).pack(anchor="w", pady=(10, 2))

        self._gloss_label = tk.Label(
            right,
            text="Chưa có ký hiệu nào trong câu.",
            anchor="w",
            justify=tk.LEFT,
            wraplength=375,
            fg="#6EE7B7",
            bg="#111827",
            padx=10,
            pady=6,
            font=("Segoe UI", 9, "bold"),
        )
        self._gloss_label.pack(fill=tk.X)

        tk.Label(
            right,
            text="Câu hoàn chỉnh sẽ đọc (có thể sửa trực tiếp):",
            font=("Segoe UI", 10, "bold"),
            fg="#F9FAFB",
            bg="#1F2937",
        ).pack(anchor="w", pady=(8, 4))

        self._sentence_box = tk.Text(
            right,
            height=3,
            wrap=tk.WORD,
            font=("Segoe UI", 12, "bold"),
            bg="#111827",
            fg="#F9FAFB",
            insertbackground="#F9FAFB",
            relief=tk.FLAT,
            padx=10,
            pady=8,
        )
        self._sentence_box.pack(fill=tk.X)
        self._sentence_box.bind("<KeyRelease>", self._on_sentence_edited)

        self._auto_speak_var = tk.BooleanVar(value=self.model.auto_speak_sentence)
        self._chk_auto_speak = tk.Checkbutton(
            right,
            text="Tự động hoàn thiện & đọc to cả câu khi ngừng ký (~1.5s)",
            variable=self._auto_speak_var,
            command=self._handle_toggle_auto_speak,
            fg="#D1D5DB",
            bg="#1F2937",
            selectcolor="#111827",
            activebackground="#1F2937",
            activeforeground="#F9FAFB",
            font=("Segoe UI", 9),
        )
        self._chk_auto_speak.pack(anchor="w", pady=(6, 4))

        sentence_actions = tk.Frame(right, bg="#1F2937")
        sentence_actions.pack(fill=tk.X, pady=(8, 8))

        self._btn_undo = tk.Button(
            sentence_actions,
            text="Xóa từ cuối",
            command=self._handle_undo_word,
            bg="#4B5563",
            fg="white",
            disabledforeground="#9CA3AF",
            relief=tk.FLAT,
            padx=8,
            pady=7,
            font=("Segoe UI", 9, "bold"),
        )
        self._btn_undo.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        self._btn_clear_sentence = tk.Button(
            sentence_actions,
            text="Xóa câu",
            command=self._handle_clear_sentence,
            bg="#7F1D1D",
            fg="white",
            disabledforeground="#9CA3AF",
            relief=tk.FLAT,
            padx=8,
            pady=7,
            font=("Segoe UI", 9, "bold"),
        )
        self._btn_clear_sentence.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        self._btn_polish = tk.Button(
            sentence_actions,
            text="Hoàn thiện câu",
            command=self._handle_polish_sentence,
            bg="#7C3AED",
            fg="white",
            activebackground="#6D28D9",
            disabledforeground="#9CA3AF",
            relief=tk.FLAT,
            padx=8,
            pady=7,
            font=("Segoe UI", 9, "bold"),
        )
        self._btn_polish.pack(side=tk.LEFT, expand=True, fill=tk.X)

        read_row = tk.Frame(right, bg="#1F2937")
        read_row.pack(fill=tk.X, pady=(2, 10))

        self._btn_confirm = tk.Button(
            read_row,
            text="🔊 Đọc cả câu hoàn chỉnh",
            command=self._handle_confirm_sentence,
            bg="#2563EB",
            fg="white",
            activebackground="#1D4ED8",
            disabledforeground="#9CA3AF",
            relief=tk.FLAT,
            pady=11,
            font=("Segoe UI", 10, "bold"),
        )
        self._btn_confirm.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self._btn_replay = tk.Button(
            read_row,
            text="Đọc lại",
            command=self._handle_replay_sentence,
            bg="#1D4ED8",
            fg="white",
            activebackground="#1E40AF",
            disabledforeground="#9CA3AF",
            relief=tk.FLAT,
            padx=12,
            pady=11,
            font=("Segoe UI", 10, "bold"),
        )
        self._btn_replay.pack(side=tk.LEFT)

        self._audio_label = tk.Label(
            right,
            text="",
            anchor="w",
            justify=tk.LEFT,
            wraplength=375,
            fg="#93C5FD",
            bg="#111827",
            padx=10,
            pady=8,
            font=("Segoe UI", 9),
        )
        self._audio_label.pack(fill=tk.X, pady=(0, 8))

        self._error_label = tk.Label(
            right,
            text="",
            anchor="w",
            justify=tk.LEFT,
            wraplength=375,
            fg="#FCA5A5",
            bg="#450A0A",
            padx=10,
            pady=8,
            font=("Segoe UI", 9),
        )

        if self._mock_mode:
            mock_box = tk.LabelFrame(
                right,
                text="Màn hình thử độc lập (Mock)",
                fg="#FCD34D",
                bg="#1F2937",
                padx=8,
                pady=6,
                font=("Segoe UI", 9, "bold"),
            )
            mock_box.pack(fill=tk.X, side=tk.BOTTOM, pady=(6, 0))
            for label, key in (
                ("Thử 'ok' (thêm từ vào câu)", "ok"),
                ("Thử 'uncertain'", "uncertain"),
                ("Thử 'invalid_clip'", "invalid_clip"),
            ):
                tk.Button(
                    mock_box,
                    text=label,
                    command=lambda k=key: self._trigger_mock(k),
                    bg="#374151",
                    fg="#F9FAFB",
                    relief=tk.FLAT,
                    pady=3,
                    font=("Segoe UI", 9),
                ).pack(fill=tk.X, pady=2)
            tk.Button(
                mock_box,
                text="Thử lỗi camera",
                command=lambda: self.show_camera_error("Camera 0 đang bận ở ứng dụng khác."),
                bg="#7F1D1D",
                fg="white",
                relief=tk.FLAT,
                pady=3,
                font=("Segoe UI", 9),
            ).pack(fill=tk.X, pady=2)

    def _bind_shortcuts(self) -> None:
        def on_space(event: Any) -> None:
            if event.widget is self._sentence_box:
                return
            if self.model.can_finish:
                self._handle_finish()
            elif self.model.can_start:
                self._handle_start()

        def on_escape(_event: Any) -> None:
            if self.model.can_cancel:
                self._handle_cancel()

        self.root.bind("<space>", on_space)
        self.root.bind("<Escape>", on_escape)

    def _trigger_mock(self, key: str) -> None:
        turn_id = f"mock-{self.model.sentence_revision + 1}-{key}"
        self.model.set_processing(turn_id)
        self.model.apply_result(turn_id, MOCK_RESULTS[key], latency_s=0.18)
        self.refresh_ui()

    def _on_sentence_edited(self, _event: Any = None) -> None:
        if self._updating_sentence:
            return
        raw = self._sentence_box.get("1.0", "end-1c")
        self.model.set_sentence_text(raw)
        self._update_button_states()

    def _handle_toggle_auto(self) -> None:
        new_mode = not self.model.auto_mode
        if self._on_toggle_auto is not None:
            self._on_toggle_auto(new_mode)
        else:
            self.model.set_auto_mode(new_mode)
            self.refresh_ui()

    def _handle_start(self) -> None:
        if not self.model.can_start:
            return
        if self._on_start is not None:
            self._on_start()

    def _handle_finish(self) -> None:
        if not self.model.can_finish:
            return
        if self._on_finish is not None:
            self._on_finish()

    def _handle_cancel(self) -> None:
        if not self.model.can_cancel:
            return
        if self._on_cancel is not None:
            self._on_cancel()

    def _handle_resign(self) -> None:
        self.model.request_resign()
        self.refresh_ui()
        if self._on_resign is not None:
            self._on_resign()

    def _handle_toggle_auto_speak(self) -> None:
        self.model.auto_speak_sentence = bool(self._auto_speak_var.get())

    def _handle_pick_suggestion(self, idx: int) -> None:
        picked = self.model.select_suggestion(idx)
        if picked is not None:
            self.refresh_ui()

    def _handle_undo_word(self) -> None:
        if self.model.undo_last_word() is not None:
            self.refresh_ui()

    def _handle_clear_sentence(self) -> None:
        self.model.clear_sentence()
        self.refresh_ui()

    def _handle_polish_sentence(self) -> None:
        if not self.model.can_polish_sentence:
            return
        text = self.model.sentence_text.strip()
        if self._on_polish_sentence is not None:
            self._on_polish_sentence(text)
        else:
            from sentence import polish_sentence_offline

            polished = polish_sentence_offline(text)
            self.model.apply_polished_sentence(polished, "Đã chuẩn hóa câu cơ bản (offline).")
            self.refresh_ui()

    def _handle_confirm_sentence(self) -> None:
        confirmed = self.model.confirm_sentence()
        if confirmed is None:
            return
        turn_id, text = confirmed
        self.refresh_ui()
        if self._on_confirm_sentence is not None:
            self._on_confirm_sentence(turn_id, text)
        elif self._mock_mode:
            self.show_audio_status(f"[Mock] Đã gửi đọc cả câu ({turn_id}): “{text}”", is_error=False)

    def _handle_replay_sentence(self) -> None:
        replayed = self.model.replay_sentence()
        if replayed is None:
            return
        turn_id, text = replayed
        self.refresh_ui()
        if self._on_confirm_sentence is not None:
            self._on_confirm_sentence(turn_id, text)
        elif self._mock_mode:
            self.show_audio_status(f"[Mock] Đang đọc lại cả câu ({turn_id}): “{text}”", is_error=False)

    def _handle_reopen_camera(self) -> None:
        try:
            cam_idx = int(self._cam_var.get())
        except ValueError:
            cam_idx = 0
        if self._on_reopen_camera is not None:
            self._on_reopen_camera(cam_idx)
        elif self._mock_mode:
            self.model.set_ready(f"[Mock] Đã mở lại camera {cam_idx}.")
            self.refresh_ui()

    def _handle_close(self) -> None:
        if self._on_close is not None:
            self._on_close()
        try:
            self.root.destroy()
        except Exception:
            pass

    # ---- API công khai cho Khôi (app.py) gọi an toàn từ luồng nền ----

    def call_on_ui(self, fn: Callable[[], None]) -> None:
        try:
            self.root.after(0, fn)
        except Exception:
            pass

    def show_frame(self, frame_rgb: np.ndarray) -> None:
        """Hiển thị một khung hình RGB uint8 (H, W, 3) lên khung xem webcam."""
        if frame_rgb is None or frame_rgb.ndim != 3:
            return
        h, w = frame_rgb.shape[:2]
        target_w = max(320, self._video_label.winfo_width() or 640)
        target_h = max(240, self._video_label.winfo_height() or 480)
        scale = min(target_w / w, target_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        pil_img = self._Image.fromarray(frame_rgb)
        if abs(new_w - w) > 2 or abs(new_h - h) > 2:
            pil_img = pil_img.resize((new_w, new_h), self._Image.Resampling.BILINEAR)
        photo = self._ImageTk.PhotoImage(image=pil_img)
        self._photo_ref = photo
        self._video_label.configure(image=photo, text="")

    def show_camera_error(self, message: str) -> None:
        self.model.set_camera_error(message)
        self._photo_ref = None
        self._video_label.configure(image="", text="Camera không khả dụng.\nNhấn 'Mở lại camera' ở góc trên.")
        self.refresh_ui()

    def show_model_error(self, message: str) -> None:
        self.model.set_model_error(message)
        self.refresh_ui()

    def show_audio_status(self, message: str, *, is_error: bool = False) -> None:
        self.model.set_audio_status(message, is_error=is_error)
        self.refresh_ui()

    def _update_button_states(self) -> None:
        tk = self._tk
        self._btn_start.configure(state=tk.NORMAL if self.model.can_start else tk.DISABLED)
        self._btn_finish.configure(state=tk.NORMAL if self.model.can_finish else tk.DISABLED)
        self._btn_cancel.configure(state=tk.NORMAL if self.model.can_cancel else tk.DISABLED)
        self._btn_resign.configure(state=tk.NORMAL if self.model.can_resign else tk.DISABLED)
        self._btn_undo.configure(state=tk.NORMAL if self.model.can_undo_word else tk.DISABLED)
        self._btn_clear_sentence.configure(state=tk.NORMAL if self.model.can_clear_sentence else tk.DISABLED)
        self._btn_polish.configure(state=tk.NORMAL if self.model.can_polish_sentence else tk.DISABLED)
        self._btn_confirm.configure(state=tk.NORMAL if self.model.can_confirm_sentence else tk.DISABLED)
        can_replay = (not self.model.polishing) and bool(self.model.sentence_text.strip())
        self._btn_replay.configure(state=tk.NORMAL if can_replay else tk.DISABLED)

    def refresh_ui(self) -> None:
        tk = self._tk
        self._status_label.configure(text=self.model.status_text)
        self._audio_label.configure(text=self.model.audio_status_text)
        self._gloss_label.configure(text=self.model.gloss_chain_text)
        if bool(self._auto_speak_var.get()) != self.model.auto_speak_sentence:
            self._auto_speak_var.set(self.model.auto_speak_sentence)

        if self.model.detected_hands > 0:
            self._hand_badge.configure(text=f"✋ Đã bắt: {self.model.detected_hands} tay", fg="#34D399")
        else:
            self._hand_badge.configure(text="Chưa thấy tay", fg="#9CA3AF")

        if self.model.lighting_warning and self.model.phase != "camera_error":
            self._lighting_label.configure(text=f"⚠ {self.model.lighting_warning}")
            self._lighting_label.pack(fill=tk.X, pady=(4, 0), before=self._status_label)
        else:
            self._lighting_label.pack_forget()

        if self.model.auto_mode:
            self._btn_mode.configure(text="Chế độ: Tự động (Liên tục)", bg="#059669", activebackground="#047857")
            if self.model.auto_state == "signing":
                badge_text = f"● Đang tự động thu ({self.model.recorded_frames} khung)"
                badge_color = "#F87171"
            elif self.model.pending_inferences > 0:
                badge_text = f"⏳ Đang dịch ({self.model.pending_inferences} clip chờ)"
                badge_color = "#FBBF24"
            elif self.model.auto_state == "armed":
                badge_text = "● Đã chốt từ — cử động tay tiếp để ký từ mới"
                badge_color = "#60A5FA"
            else:
                badge_text = "● Tự động: Đưa tay vào khung để bắt đầu ký..."
                badge_color = "#34D399"
            self._auto_badge.configure(text=badge_text, fg=badge_color)
            self._motion_bar["value"] = min(100, int(self.model.motion_level * 400))
        else:
            self._btn_mode.configure(text="Chế độ: Thủ công", bg="#4B5563", activebackground="#374151")
            self._auto_badge.configure(text="○ Chế độ Thủ công (nhấn Space để Bắt đầu / Kết thúc)", fg="#9CA3AF")
            self._motion_bar["value"] = 0

        if self.model.technical_error:
            self._error_label.configure(text=f"Thông báo kỹ thuật:\n{self.model.technical_error}")
            self._error_label.pack(fill=tk.X, pady=(0, 8))
        else:
            self._error_label.pack_forget()

        for idx, btn in enumerate(self._suggestion_buttons):
            if idx < len(self.model.suggestions):
                word, score = self.model.suggestions[idx]
                btn.configure(
                    text=f"{idx + 1}. {word}  ({score * 100:.1f}%)",
                    state=tk.NORMAL,
                    bg="#2563EB" if word == self.model.selected_text else "#374151",
                )
            else:
                btn.configure(text=f"{idx + 1}. —", state=tk.DISABLED, bg="#1F2937")

        current_box = self._sentence_box.get("1.0", "end-1c")
        if current_box != self.model.sentence_text:
            self._updating_sentence = True
            self._sentence_box.delete("1.0", tk.END)
            if self.model.sentence_text:
                self._sentence_box.insert("1.0", self.model.sentence_text)
            self._updating_sentence = False

        self._update_button_states()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Chạy giao diện VSL ở chế độ thử độc lập")
    parser.add_argument("--mock", action="store_true", default=True, help="Bật màn hình thử 3 kết quả mẫu")
    args = parser.parse_args()

    win = VSLWindow(mock_mode=args.mock)
    win.run()
