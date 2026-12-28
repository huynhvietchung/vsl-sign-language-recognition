from pathlib import Path
import json
import threading
from typing import Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch
from torch import nn

import infer as base


class CNNBiGRU(nn.Module):
    """CNN-1D + 2-layer BiGRU classifier matching vsl_cnn_bigru_best.pt."""

    def __init__(self, input_dim: int = 96, nclass: int = 1378, cnn_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, cnn_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(cnn_dim, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, nclass),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        _, h = self.gru(x)
        return self.fc(torch.cat([h[-2], h[-1]], dim=1))


class VSLPredictor:
    """Predictor for the web demo using the trained CNN+BiGRU checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        label_map_path: str | Path | None = None,
        min_hand_frames: int = 2,
        top_k: int = 5,
    ):
        root = Path(__file__).resolve().parent.parent / "drive_train_data"
        ckpt_path = Path(checkpoint_path) if checkpoint_path else root / "vsl_cnn_bigru_best.pt"
        lmap_path = Path(label_map_path) if label_map_path else root / "label_map.json"

        if not ckpt_path.is_file():
            raise base.ModelLoadError(f"Không tìm thấy checkpoint: {ckpt_path}")
        if not lmap_path.is_file():
            raise base.ModelLoadError(f"Không tìm thấy label_map.json: {lmap_path}")

        with open(lmap_path, encoding="utf-8") as f:
            label_map = json.load(f)
        self.labels = [k for k, _ in sorted(label_map.items(), key=lambda kv: int(kv[1]))]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CNNBiGRU(input_dim=96, nclass=len(self.labels)).to(self.device)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

        self.min_hand_frames = min_hand_frames
        self.top_k = top_k
        self._lock = threading.Lock()
        self._mp = mp
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        models_dir = Path(__file__).resolve().parent / "models"
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "hand_landmarker.task")),
            num_hands=2,
        )
        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "pose_landmarker_lite.task")),
        )
        self._hand_detector = mp_vision.HandLandmarker.create_from_options(hand_opts)
        self._pose_detector = mp_vision.PoseLandmarker.create_from_options(pose_opts)

    def predict_clip(self, frames_bgr: Sequence[np.ndarray]) -> dict[str, object]:
        if not frames_bgr or not all(base._is_valid_frame(frame) for frame in frames_bgr):
            return {"status": "invalid_clip", "suggestions": []}
        if self._hand_detector is None or self._pose_detector is None:
            raise base.ModelLoadError("Bộ dò MediaPipe chưa được khởi tạo.")

        with self._lock:
            frames32 = base._sample_32_rgb_for_tasks(frames_bgr, self._clahe)
            sequence = np.zeros((32, 96), dtype=np.float32)
            for index, rgb in enumerate(frames32):
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                hand = self._hand_detector.detect(image)
                pose = self._pose_detector.detect(image)
                sequence[index] = base._extract_96_frame_features(hand, pose)

            hand_count = int((sequence[:, 94:96] > 0.5).any(axis=1).sum())
            if hand_count < self.min_hand_frames:
                return {"status": "invalid_clip", "suggestions": []}

            x = torch.from_numpy(sequence[None]).to(self.device)
            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_idx = np.argsort(-probs)[: self.top_k]
        suggestions = [(self.labels[int(i)], round(float(probs[int(i)]), 4)) for i in top_idx]
        return {"status": "ok", "suggestions": suggestions}
