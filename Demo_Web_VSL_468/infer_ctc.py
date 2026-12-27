"""Continuous VSL sentence predictor using the trained CTC model."""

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


class CNNBiGRUCTC(nn.Module):
    """CNN-1D + 2-layer BiGRU + Linear CTC head matching vsl_ctc_best.pt."""

    def __init__(
        self,
        input_dim: int = 96,
        vocab_size: int = 1673,
        cnn_dim: int = 128,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, cnn_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_dim),
            nn.ReLU(),
            nn.Conv1d(cnn_dim, cnn_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            cnn_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.head = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        logits = self.head(h)
        return torch.log_softmax(logits, dim=-1).transpose(0, 1)


class VSLCTCPredictor:
    """Loads vsl_ctc_best.pt + ctc_vocab.json and decodes a long sequence into 1 sentence."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        vocab_path: str | Path | None = None,
    ):
        root = Path(__file__).resolve().parent.parent / "drive_train_data"
        ckpt_path = Path(checkpoint_path) if checkpoint_path else root / "vsl_ctc_best.pt"
        v_path = Path(vocab_path) if vocab_path else root / "ctc_vocab.json"

        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy CTC checkpoint: {ckpt_path}")
        if not v_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ctc_vocab.json: {v_path}")

        with open(v_path, encoding="utf-8") as f:
            vocab: dict[str, int] = json.load(f)
        self.id_to_word: dict[int, str] = {int(v): k for k, v in vocab.items()}

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model = CNNBiGRUCTC(
            input_dim=int(ckpt.get("input_dim", 96)),
            vocab_size=int(ckpt.get("vocab_size", len(vocab))),
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.min_hand_frames = 2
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

        with self._lock:
            # Use the exact same CLAHE + 32-frame sampling per gesture as training features
            n = len(frames_bgr)
            if n <= 180:
                frames_rgb = base._sample_32_rgb_for_tasks(frames_bgr, self._clahe)
            else:
                chunk_size = 120
                frames_rgb = []
                for start in range(0, n, chunk_size):
                    chunk = frames_bgr[start : start + chunk_size]
                    if len(chunk) >= 8:
                        frames_rgb.extend(base._sample_32_rgb_for_tasks(chunk, self._clahe))
            sequence = np.zeros((len(frames_rgb), 96), dtype=np.float32)
            for index, rgb in enumerate(frames_rgb):
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                hand = self._hand_detector.detect(image)
                pose = self._pose_detector.detect(image)
                sequence[index] = base._extract_96_frame_features(hand, pose)

            hand_count = int((sequence[:, 94:96] > 0.5).any(axis=1).sum())
            if hand_count < self.min_hand_frames:
                return {"status": "invalid_clip", "suggestions": []}

            sentence = self.predict_features(sequence)

        if not sentence:
            # Fallback: pick top non-blank token if CTC greedy decode returned all blanks
            arr = np.asarray(sequence, dtype=np.float32)
            with torch.no_grad():
                lp = self.model(torch.from_numpy(arr).unsqueeze(0))[:, 0, 1:]  # (T, V-1)
                best_vals, best_ids = lp.max(dim=-1)
                top_t = int(best_vals.argmax().item())
                word = self.id_to_word.get(int(best_ids[top_t].item()) + 1, "")
                conf = round(float(torch.exp(best_vals[top_t]).item()), 4)
            if word:
                return {"status": "ok", "suggestions": [(word, conf)]}
            return {"status": "ok", "suggestions": [("(Chưa nhận diện được)", 0.0)]}
        return {"status": "ok", "suggestions": [(sentence, 1.0)]}

    @torch.no_grad()
    def predict_features(self, features: np.ndarray | Sequence[Sequence[float]]) -> str:
        """Decode a (T, 96) feature sequence into a Vietnamese sentence."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 96:
            raise ValueError(f"Expected shape (T, 96), got {arr.shape}")
        x = torch.from_numpy(arr).unsqueeze(0)  # (1, T, 96)
        log_probs = self.model(x)  # (T, 1, V)
        preds = log_probs.argmax(dim=-1).squeeze(1).tolist()

        words: list[str] = []
        prev = -1
        for idx in preds:
            if idx != 0 and idx != prev:
                w = self.id_to_word.get(idx, "")
                if w:
                    words.append(w)
            prev = idx
        return " ".join(words)
