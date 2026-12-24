"""Tải tự động 2 tệp MediaPipe .task vào thư mục models/ (chạy đa nền tảng Windows/macOS/Linux)."""

from pathlib import Path
from urllib.request import urlretrieve

MODELS_DIR = Path(__file__).resolve().parent / "models"
TASKS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
}


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in TASKS.items():
        target = MODELS_DIR / filename
        if target.is_file() and target.stat().st_size > 0:
            print(f"[Đã có] {target}")
            continue
        print(f"[Đang tải] {filename} ...")
        tmp = target.with_suffix(".part")
        urlretrieve(url, tmp)
        tmp.replace(target)
        print(f"[Xong] {target} ({target.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
