"""Extract (32, 96) features from MP4 videos using Demo_Web_VSL_468/infer.py's exact pipeline."""

from __future__ import annotations

import csv
import sys
import unicodedata
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Demo_Web_VSL_468"))
import infer as base  # noqa: E402


def main() -> None:
    mp4_root = ROOT / "drive_train_data" / "_test_mp4" / "viesign_videos"
    out_dir = ROOT / "drive_train_data" / "features_mp4"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ROOT / "drive_train_data" / "metadata_mp4.csv"

    models_dir = ROOT / "Demo_Web_VSL_468" / "models"
    hand_detector = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "hand_landmarker.task")),
            num_hands=2,
        )
    )
    pose_detector = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "pose_landmarker_lite.task")),
        )
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    mp4_files = sorted(mp4_root.rglob("*.mp4"))
    print(f"Found {len(mp4_files)} MP4 files")

    rows: list[list[str]] = []
    for idx, mp4_path in enumerate(mp4_files):
        cap = cv2.VideoCapture(str(mp4_path))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        if len(frames) < 4:
            continue

        rgbs = base._sample_32_rgb_for_tasks(frames, clahe)
        seq = np.zeros((len(rgbs), 96), dtype=np.float32)
        for i, rgb in enumerate(rgbs):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand = hand_detector.detect(img)
            pose = pose_detector.detect(img)
            seq[i] = base._extract_96_frame_features(hand, pose)

        fname = f"clip_{idx:05d}.npy"
        np.save(out_dir / fname, seq)
        # Label from filename: "01_Bạn khỏe không.mp4" -> "Bạn khỏe không"
        stem = unicodedata.normalize("NFC", mp4_path.stem)
        label = stem.split("_", 1)[1] if "_" in stem else stem
        rows.append([fname, label])
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(mp4_files)}")

    with open(meta_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature_file", "label"])
        writer.writerows(rows)
    print(f"Done! Saved {len(rows)} clips to {out_dir} and {meta_path}")


if __name__ == "__main__":
    main()
