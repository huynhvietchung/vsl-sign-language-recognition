"""Module phát âm tiếng Việt theo hàng đợi cho ứng dụng VSL (Phần việc của Khôi).

Đáp ứng đầy đủ yêu cầu trong KE_HOACH_CAI_TIEN_VSL.md:
- Dùng đúng một hàng đợi (queue.Queue) và một luồng đọc duy nhất để tránh chồng âm.
- Theo dõi mã lượt thu (turn_id): bấm Xác nhận hai lần trên cùng một lượt chỉ đọc đúng 1 lần;
  hai lượt khác nhau chọn cùng một từ vẫn đọc cả hai lần.
- Hỗ trợ dừng sạch khi đóng ứng dụng lúc đang phát âm (shutdown()).
- Phát bằng gTTS (tiếng Việt) + pygame.mixer.music; nếu thiếu mạng/thiếu giọng đọc hoặc
  lỗi thiết bị âm thanh sẽ báo trạng thái rõ ràng để giao diện vẫn hiển thị từ đã chọn.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Optional

StatusCallback = Callable[[str, bool], None]  # (message, is_error)
SpeakBackend = Callable[[str, threading.Event], None]


def _try_windows_sapi_speak(text: str, stop_event: threading.Event) -> bool:
    """Dự phòng phát âm offline bằng Windows SpeechSynthesizer nếu mất mạng không gọi được gTTS."""
    if sys.platform != "win32" or stop_event.is_set():
        return False
    safe = text.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$vi = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'vi*' } | Select-Object -First 1; "
        "if ($vi) { $s.SelectVoice($vi.VoiceInfo.Name) }; "
        f"$s.Speak('{safe}')"
    )
    try:
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        while proc.poll() is None:
            if stop_event.is_set():
                proc.terminate()
                return True
            time.sleep(0.05)
        return proc.returncode == 0
    except Exception:
        return False


def _default_gtts_pygame_backend(text: str, stop_event: threading.Event) -> None:
    """Phát tiếng Việt bằng gTTS + pygame.mixer.music (có dự phòng Windows SAPI khi mất mạng)."""
    try:
        from gtts import gTTS
        import pygame
    except ImportError as exc:
        if _try_windows_sapi_speak(text, stop_event):
            return
        raise RuntimeError(
            "Thiếu thư viện gTTS hoặc pygame. Chạy: pip install gTTS pygame"
        ) from exc

    if stop_event.is_set():
        return

    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()
    except Exception as exc:
        if _try_windows_sapi_speak(text, stop_event):
            return
        raise RuntimeError(f"Không khởi tạo được thiết bị âm thanh (loa): {exc}") from exc

    fd, tmp_path = tempfile.mkstemp(prefix="vsl_tts_", suffix=".mp3")
    os.close(fd)
    try:
        try:
            gTTS(text=text, lang="vi").save(tmp_path)
        except Exception as gtts_exc:
            if _try_windows_sapi_speak(text, stop_event):
                return
            raise RuntimeError(f"Không tạo được giọng gTTS (kiểm tra kết nối mạng): {gtts_exc}") from gtts_exc

        if stop_event.is_set():
            return

        pygame.mixer.music.load(tmp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            if stop_event.is_set():
                pygame.mixer.music.stop()
                break
            time.sleep(0.05)
    finally:
        try:
            if pygame.mixer.get_init():
                pygame.mixer.music.unload()
        except Exception:
            pass
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class VietnameseTTS:
    """Bộ đọc tiếng Việt bất đồng bộ dùng 1 hàng đợi + 1 luồng nền, chống đọc trùng theo turn_id."""

    def __init__(
        self,
        *,
        on_status: Optional[StatusCallback] = None,
        backend: Optional[SpeakBackend] = None,
    ) -> None:
        self._on_status = on_status
        self._backend: SpeakBackend = backend or _default_gtts_pygame_backend
        self._queue: queue.Queue[Optional[tuple[Optional[str], str]]] = queue.Queue()
        self._lock = threading.Lock()
        self._confirmed_turns: set[str] = set()
        self._stop_event = threading.Event()
        self._closed = False
        self._speaking = False

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="vsl-tts-worker",
            daemon=True,
        )
        self._worker.start()

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def has_confirmed(self, turn_id: str | int) -> bool:
        with self._lock:
            return str(turn_id) in self._confirmed_turns

    def _emit_status(self, message: str, *, is_error: bool = False) -> None:
        cb = self._on_status
        if cb is not None:
            try:
                cb(message, is_error)
            except Exception:
                pass

    def speak(self, text: str, turn_id: Optional[str | int] = None) -> bool:
        """Đưa văn bản tiếng Việt vào hàng đợi đọc.

        Args:
            text: Nội dung tiếng Việt đã được người dùng xác nhận.
            turn_id: Mã lượt thu. Nếu cùng ``turn_id`` đã được xác nhận trước đó,
                lệnh này sẽ bị bỏ qua và trả về ``False`` (tránh bấm đúp đọc 2 lần).

        Returns:
            ``True`` nếu đã đưa vào hàng đợi đọc, ``False`` nếu văn bản rỗng,
            lượt đã đọc rồi hoặc TTS đã đóng.
        """
        clean = (text or "").strip()
        if not clean:
            return False

        key = str(turn_id) if turn_id is not None else None
        with self._lock:
            if self._closed or self._stop_event.is_set():
                return False
            if key is not None:
                if key in self._confirmed_turns:
                    return False
                self._confirmed_turns.add(key)

        self._queue.put((key, clean))
        return True

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:
                self._queue.task_done()
                break

            _, text = item
            if self._stop_event.is_set():
                self._queue.task_done()
                break

            with self._lock:
                self._speaking = True
            self._emit_status(f"Đang phát âm: “{text}”", is_error=False)
            try:
                self._backend(text, self._stop_event)
                if not self._stop_event.is_set():
                    self._emit_status(f"Đã đọc xong: “{text}”", is_error=False)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self._emit_status(
                        f"Đã chọn “{text}” nhưng không phát được âm thanh "
                        f"(kiểm tra loa, mạng hoặc giọng tiếng Việt): {exc}",
                        is_error=True,
                    )
            finally:
                with self._lock:
                    self._speaking = False
                self._queue.task_done()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Chờ các mục trong hàng đợi đọc xong (hữu ích cho kiểm thử)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0 and not self.is_speaking:
                return True
            time.sleep(0.02)
        return self._queue.unfinished_tasks == 0 and not self.is_speaking

    def shutdown(self, timeout: float = 2.0) -> None:
        """Dừng phát âm ngay lập tức và đóng luồng nền an toàn khi thoát ứng dụng."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()

        # Xả các mục còn chờ trong hàng đợi
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

        self._queue.put(None)
        if self._worker.is_alive() and self._worker is not threading.current_thread():
            self._worker.join(timeout=timeout)

        # Đảm bảo dừng hẳn pygame mixer nếu đang mở
        try:
            import pygame

            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                pygame.mixer.music.unload()
        except Exception:
            pass


if __name__ == "__main__":
    def _log(msg: str, is_err: bool) -> None:
        prefix = "[LỖI ÂM THANH]" if is_err else "[TTS]"
        print(f"{prefix} {msg}")

    tts = VietnameseTTS(on_status=_log)
    try:
        tts.speak("cảm ơn", turn_id="demo-1")
        tts.speak("cảm ơn", turn_id="demo-1")  # bị chặn vì trùng lượt
        tts.speak("xin chào", turn_id="demo-2")
        tts.wait_idle(timeout=10.0)
    finally:
        tts.shutdown()
