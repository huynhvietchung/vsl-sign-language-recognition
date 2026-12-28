"""Predictor for the web demo using the Kaggle 3,315-class CNN+BiGRU checkpoint."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch
from torch import nn

import infer as base


class CNNBiGRUKaggle(nn.Module):
    """CNN-1D + 2-layer BiGRU classifier matching kaggle_vsl_best.pt (201-dim, 3315 classes)."""

    def __init__(self, in_dim: int = 201, nclass: int = 3315, cnn_dim: int = 256, hidden: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, cnn_dim, 3, padding=1),
            nn.BatchNorm1d(cnn_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(cnn_dim, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, nclass),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        _, h = self.gru(x)
        return self.fc(torch.cat([h[-2], h[-1]], dim=1))


def _extract_201_features(hand_result, pose_result) -> np.ndarray:
    """Extract 201-dim vector: 25 pose landmarks (75) + 21 left hand (63) + 21 right hand (63)."""
    vec = np.zeros(201, dtype=np.float32)
    if pose_result.pose_landmarks:
        lms = pose_result.pose_landmarks[0]
        for i in range(min(25, len(lms))):
            vec[i * 3 : i * 3 + 3] = [lms[i].x, lms[i].y, lms[i].z]

    if hand_result.hand_landmarks:
        for idx, hand_lms in enumerate(hand_result.hand_landmarks[:2]):
            offset = 75 + idx * 63
            for j in range(min(21, len(hand_lms))):
                vec[offset + j * 3 : offset + j * 3 + 3] = [hand_lms[j].x, hand_lms[j].y, hand_lms[j].z]
    return vec


class VSLKagglePredictor:
    """Loads kaggle_vsl_best.pt + kaggle_label_map.json for 3,315-class VSL inference."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        label_map_path: str | Path | None = None,
        top_k: int = 5,
    ):
        root = Path(__file__).resolve().parent.parent / "drive_train_data"
        ckpt_path = Path(checkpoint_path) if checkpoint_path else root / "kaggle_vsl_best.pt"
        lmap_path = Path(label_map_path) if label_map_path else root / "kaggle_label_map.json"

        if not ckpt_path.is_file():
            raise base.ModelLoadError(f"Không tìm thấy checkpoint: {ckpt_path}")
        if not lmap_path.is_file():
            raise base.ModelLoadError(f"Không tìm thấy kaggle_label_map.json: {lmap_path}")

        with open(lmap_path, encoding="utf-8") as f:
            label_map = json.load(f)
        self.labels = [k for k, _ in sorted(label_map.items(), key=lambda kv: int(kv[1]))]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CNNBiGRUKaggle(in_dim=201, nclass=len(self.labels)).to(self.device)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

        self.top_k = top_k
        self._lock = threading.Lock()
        self._mp = mp
        models_dir = Path(__file__).resolve().parent / "models"
        self._hand_detector = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "hand_landmarker.task")),
                num_hands=2,
            )
        )
        self._pose_detector = mp_vision.PoseLandmarker.create_from_options(
            mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "pose_landmarker_lite.task")),
            )
        )

    def predict_clip(self, frames_bgr: Sequence[np.ndarray]) -> dict[str, object]:
        if not frames_bgr or not all(base._is_valid_frame(frame) for frame in frames_bgr):
            return {"status": "invalid_clip", "suggestions": []}

        with self._lock:
            idx = np.linspace(0, len(frames_bgr) - 1, 60, dtype=int)
            sequence = np.zeros((60, 201), dtype=np.float32)
            for i, frame_idx in enumerate(idx):
                rgb = cv2.cvtColor(frames_bgr[int(frame_idx)], cv2.COLOR_BGR2RGB)
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                hand = self._hand_detector.detect(image)
                pose = self._pose_detector.detect(image)
                sequence[i] = _extract_201_features(hand, pose)

            if float(np.abs(sequence[:, 75:]).sum()) < 1e-4:
                return {"status": "invalid_clip", "suggestions": []}

            x = torch.from_numpy(sequence[None]).to(self.device)
            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_idx = np.argsort(-probs)[: self.top_k]
        suggestions = [(self.labels[int(i)], round(float(probs[int(i)]), 4)) for i in top_idx]
        return {"status": "ok", "suggestions": suggestions}
