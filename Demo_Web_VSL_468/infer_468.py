"""Runtime adapter for the VSL 468 two-branch checkpoint.

Place this file next to the existing ``infer.py`` from Demo_Web_VSL_432.zip,
copy the required model files into ``vsl_app/models/``, then change app.py to
import VSLPredictor from this module. The existing UI/capture/TTS API stays the
same: ``predict_clip(frames_bgr)`` returns the same result dictionary.

The 468 checkpoint is an additional branch. It is blended with the existing
432 score; it must not replace VSL_Top1.npz or the other 432 assets.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import infer as base


class _HaiNhanh(nn.Module):
    """The two-encoder CNN + BiGRU architecture saved in the 468 checkpoint."""

    def __init__(self, dip_dim: int, old_dim: int) -> None:
        super().__init__()

        def encoder(input_dim: int, channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(input_dim, channels, 1, bias=False),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                nn.Dropout1d(0.18),
                nn.Conv1d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm1d(channels),
                nn.GELU(),
            )

        self.dip = encoder(dip_dim, 128)
        self.cu = encoder(old_dim, 96)
        self.gru = nn.GRU(224, 112, batch_first=True, bidirectional=True)
        self.out = nn.BatchNorm1d(448)
        self.labels = nn.Linear(448, 447, bias=False)

    def embed(self, dip: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
        a = self.dip(dip.transpose(1, 2))
        b = self.cu(old.transpose(1, 2))
        sequence = torch.cat([a, b], dim=1).transpose(1, 2)
        sequence, _ = self.gru(sequence)
        pooled = torch.cat([sequence.mean(1), sequence.amax(1)], dim=1)
        return F.normalize(self.out(pooled))


def _resample(feature: np.ndarray, times: np.ndarray, target: np.ndarray) -> np.ndarray:
    n, count, dim = feature.shape
    result = np.empty((n, target.shape[1], dim), dtype=np.float32)
    for i in range(n):
        right = np.searchsorted(times[i], target[i], side="left").clip(0, count - 1)
        left = (right - 1).clip(0)
        weight = np.clip(
            (target[i] - times[i, left]) / np.maximum(times[i, right] - times[i, left], 1e-5),
            0,
            1,
        )[:, None]
        result[i] = feature[i, left] + weight * (feature[i, right] - feature[i, left])
    return result


def _make_base_groups(data: Sequence[np.ndarray], pca: tuple[np.ndarray, np.ndarray]) -> list[np.ndarray]:
    """Build the same eight feature groups used by the 468 offline pipeline."""
    joints, body, hog = data
    n, t = joints.shape[:2]
    seen = np.any(joints != 0, axis=(3, 4))
    valid = body.any((2, 3))

    def interpolate(values: np.ndarray, yes: np.ndarray) -> np.ndarray:
        values = values.reshape(n, t, -1)
        output = np.zeros_like(values)
        grid = np.arange(t)
        for i in range(n):
            known = np.flatnonzero(yes[i])
            if known.size:
                ix = np.searchsorted(known, grid).clip(0, len(known) - 1)
                left = known[(ix - 1).clip(0)]
                right = known[ix]
                weight = np.clip((grid - left) / np.maximum(1, right - left), 0, 1)[:, None]
                output[i] = values[i, left] + weight * (values[i, right] - values[i, left])
        return output

    body = interpolate(body.clip(-3, 3), valid).reshape(n, t, 15, 3)
    shoulder, wrists, elbows, face = body[:, :, 1:3], body[:, :, 5:7], body[:, :, 3:5], body[:, :, 0:1]
    arms = np.concatenate(
        [
            wrists - face,
            wrists - shoulder,
            elbows - shoulder,
            wrists - elbows,
            wrists[:, :, 0:1] - wrists[:, :, 1:2],
        ],
        axis=2,
    ).reshape(n, t, -1)
    bones = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
    groups = [arms, arms - arms.mean(1, keepdims=True), np.gradient(arms, axis=1)]
    sides: list[list[np.ndarray]] = [[] for _ in range(5)]
    for side in range(2):
        q = joints[:, :, side]
        keep = seen[:, :, side]
        finger = q - q[:, :, :1]
        scale = np.maximum(
            0.02,
            0.5 * (np.linalg.norm(finger[:, :, 9], axis=-1) + np.linalg.norm(q[:, :, 5] - q[:, :, 17], axis=-1)),
        )
        finger = (finger / scale[:, :, None, None]).clip(-4, 4)
        bone = finger[:, :, 1:] - finger[:, :, bones]
        direction = bone / np.maximum(0.045, np.linalg.norm(bone, axis=-1, keepdims=True))
        selected = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]
        tips = finger[:, :, selected]
        ia, ib = np.triu_indices(len(selected), k=1)
        distances = np.linalg.norm(tips[:, :, ia] - tips[:, :, ib], axis=-1)
        position = q[:, :, [0, 5, 9, 13, 17], :2].mean(2)
        position = np.where(keep[:, :, None], position, wrists[:, :, side, :2])
        hog_pca = (hog[:, :, side] - pca[0]) @ pca[1]
        hog_pca *= hog[:, :, side].any(-1, keepdims=True)
        for bucket, values in zip(
            sides,
            (
                interpolate(finger, keep),
                interpolate(direction, keep),
                interpolate(distances, keep),
                position,
                hog_pca,
            ),
        ):
            bucket.append(values)
    groups.extend(np.concatenate(pair, axis=-1).astype(np.float32) for pair in sides)
    return groups


def _make_16_groups(
    raw: Sequence[np.ndarray], times: np.ndarray, pca: tuple[np.ndarray, np.ndarray]
) -> list[np.ndarray]:
    joints, _body, _hog = raw
    n, count = joints.shape[:2]
    groups = _make_base_groups(raw, pca)

    points = joints[:, :, :, [0, 4, 8, 12, 16, 20], :2]
    both_seen = np.any(joints != 0, axis=(3, 4)).all(2)
    span = points[:, :, 0, :, None, :] - points[:, :, 1, None, :, :]
    dx = points[:, :, 0] - points[:, :, 1]
    distance = np.linalg.norm(span, axis=-1).reshape(n, count, -1)
    relation = np.concatenate([dx.reshape(n, count, -1), distance], axis=2).clip(-4, 4)
    for i in range(n):
        observed = np.flatnonzero(both_seen[i])
        if not len(observed):
            relation[i] = 0
            continue
        right = np.searchsorted(observed, np.arange(count)).clip(max=len(observed) - 1)
        left_time = observed[(right - 1).clip(0)]
        right_time = observed[right]
        weight = np.clip(
            (times[i] - times[i, left_time])
            / np.maximum(times[i, right_time] - times[i, left_time], 1e-5),
            0,
            1,
        )[:, None]
        relation[i] = relation[i, left_time] * (1 - weight) + relation[i, right_time] * weight
    groups.append(relation)

    presence = np.any(joints != 0, axis=(2, 3, 4))
    phase = np.empty((n, 12), dtype=np.float32)
    for i in range(n):
        observed = np.flatnonzero(presence[i])
        start, stop = times[i, 0], times[i, -1]
        if len(observed) >= 2:
            start = max(start, times[i, observed[0]] - 0.06)
            stop = min(stop, times[i, observed[-1]] + 0.06)
        phase[i] = np.linspace(start, stop, 12)
    return [_resample(group, times, phase) for group in groups]


def _extra_times(joints: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.08, 0.92, 8)
    seen = np.any(joints != 0, axis=(1, 2, 3))
    if seen.sum() >= 2:
        lo = max(0.015, float(grid[seen][0]) - 0.10)
        hi = min(0.985, float(grid[seen][-1]) + 0.10)
    else:
        lo, hi = 0.02, 0.98
    targets = lo + (np.arange(8) + 0.5) * (hi - lo) / 8
    choices = np.linspace(lo, hi, 97)
    chosen: list[float] = []
    for target in targets:
        anchors = np.r_[grid, chosen]
        distance = np.min(np.abs(choices[:, None] - anchors[None]), axis=1)
        cost = np.abs(choices - target) + 2 * np.maximum(0.022 - distance, 0)
        chosen.append(float(choices[np.argmin(cost)]))
    return np.sort(chosen).astype(np.float32)


def _sample_at_times(frames_bgr: Sequence[np.ndarray], times: np.ndarray) -> list[np.ndarray]:
    total = len(frames_bgr)
    indices = np.rint(times * (total - 1)).astype(int)
    sampled: list[np.ndarray] = []
    for index in indices:
        image = frames_bgr[int(index)]
        height, width = image.shape[:2]
        h2 = max(1, round(512 * height / max(width, height)))
        w2 = max(1, round(512 * width / max(width, height)))
        sampled.append(cv2.resize(image, (w2, h2), interpolation=cv2.INTER_AREA))
    return sampled


class VSLPredictor(base.VSLPredictor):
    """Drop-in 468 predictor for the existing 432 desktop demo."""

    def __init__(
        self,
        models_dir: Path | str = base.DEFAULT_MODELS_DIR,
        *,
        mode: str = "gan_85",
        use_dip: bool = True,
        min_hand_frames: int = 4,
        top_k: int = 5,
        init_detectors: bool = True,
    ) -> None:
        if not use_dip:
            raise base.ModelLoadError("Bản 468 cần nhánh 432 làm điểm nền; không dùng --no-dip.")
        super().__init__(
            models_dir=models_dir,
            mode=mode,
            use_dip=True,
            min_hand_frames=min_hand_frames,
            top_k=top_k,
            init_detectors=init_detectors,
        )
        checkpoint_path = self.models_dir / "VSL_HaiTay_468_checkpoint.npz"
        if not checkpoint_path.is_file():
            raise base.ModelLoadError(f"Thiếu checkpoint 468: {checkpoint_path}")
        selection_path = self.models_dir / "selection_validation.json"
        self._blend_weight = 0.25
        if selection_path.is_file():
            selection = json.loads(selection_path.read_text(encoding="utf-8-sig"))
            best = selection.get("best", {})
            if best.get("modes") != [16]:
                raise base.ModelLoadError("selection_validation.json không khớp cấu hình 468 mode 16.")
            self._blend_weight = float(best.get("w", 0.25))

        try:
            with np.load(checkpoint_path, allow_pickle=False) as weights:
                self._pca468 = (weights["pca_mu"].copy(), weights["pca_pc"].copy())
                self._stats468 = {
                    prefix: [
                        (weights[f"{prefix}.mu{i}"].copy(), weights[f"{prefix}.sd{i}"].copy())
                        for i in range(sum(key.startswith(f"{prefix}.mu") for key in weights.files))
                    ]
                    for prefix in ("a", "b")
                }
                self._net468 = _HaiNhanh(565, 386)
                state = {key.removeprefix("net."): torch.from_numpy(weights[key].copy())
                         for key in weights.files if key.startswith("net.")}
                self._net468.load_state_dict(state)
                self._net468.eval()
                self._bank468 = torch.from_numpy(weights["bank"].copy()).float()
                self._labels468 = torch.from_numpy(weights["labels"].copy()).long()
        except Exception as exc:
            raise base.ModelLoadError(f"Không nạp được checkpoint 468: {exc}") from exc

    @torch.inference_mode()
    def _score_468(self, raw16: Sequence[np.ndarray], times: np.ndarray, seq32: np.ndarray) -> np.ndarray:
        new_groups = _make_16_groups(raw16, times, self._pca468)
        old_groups = base._dong_hoc(seq32)

        def standardize(groups: Sequence[np.ndarray], stats: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
            normalized = [
                (np.clip((values - mean) / std, -4, 4) * (24 / values.shape[-1]) ** 0.5).astype(np.float32)
                for values, (mean, std) in zip(groups, stats)
            ]
            if len(normalized) != len(stats):
                raise ValueError("Số nhóm đặc trưng không khớp checkpoint 468.")
            return np.concatenate(normalized, axis=2)

        dip = torch.from_numpy(standardize(new_groups, self._stats468["a"]))
        old = torch.from_numpy(standardize(old_groups, self._stats468["b"]))
        z = self._net468.embed(dip, old)
        one_hot = F.one_hot(self._labels468, 447).float()
        counts = one_hot.sum(0).clamp(min=1)
        logits = 20 * (z @ F.normalize(self._net468.labels.weight).T) - counts.log()
        examples = ((18 * (z @ self._bank468.T)).exp() @ one_hot / counts).clamp(min=1e-8).log()
        return (0.6 * logits + 0.4 * examples).cpu().numpy()

    def _extract_hand_regions(self, frames_bgr: Sequence[np.ndarray]):
        base_frames = base._sample_8_bgr_for_dip(frames_bgr)
        base_raw = base._extract_dip_features(base_frames, self._holistic, self._hog)
        extra_times = _extra_times(base_raw["j"])
        extra_frames = _sample_at_times(frames_bgr, extra_times)
        extra_raw = base._extract_dip_features(extra_frames, self._holistic, self._hog)
        return base_raw, extra_times, extra_raw

    def _detect_poses(self, images):
        return [self._pose_detector.detect(image) for image in images]

    def predict_clip(self, frames_bgr: Sequence[np.ndarray]) -> dict[str, object]:
        if not frames_bgr or not all(base._is_valid_frame(frame) for frame in frames_bgr):
            return {"status": "invalid_clip", "suggestions": []}
        if self._hand_detector is None or self._pose_detector is None:
            raise base.ModelLoadError("Bộ dò MediaPipe chưa được khởi tạo.")

        with self._lock:
            # Each detector owns a separate graph. Keep its frames in temporal order
            # and finish all three graphs before releasing the predictor lock.
            with ThreadPoolExecutor(max_workers=2) as workers:
                regions = workers.submit(self._extract_hand_regions, frames_bgr)
                images = [
                    self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                    for rgb in base._sample_32_rgb_for_tasks(frames_bgr, self._clahe)
                ]
                poses = workers.submit(self._detect_poses, images)
                hands = [self._hand_detector.detect(image) for image in images]
                sequence = np.stack([
                    base._extract_96_frame_features(hand, pose)
                    for hand, pose in zip(hands, poses.result())
                ])
                base_raw, extra_times, extra_raw = regions.result()

            hand_count = int((sequence[:, 94:96] > 0.5).any(axis=1).sum())
            if hand_count < self.min_hand_frames:
                return {"status": "invalid_clip", "suggestions": []}

            dip_batch = [base_raw[key].astype(np.float32)[None] for key in ("j", "b", "h")]
            score432 = self._score_432(sequence[None], dip_batch)

            merged_times = np.r_[np.linspace(0.08, 0.92, 8), extra_times].astype(np.float32)
            order = np.argsort(merged_times, kind="stable")
            times = merged_times[order][None]
            raw16 = [
                np.concatenate([base_raw[key], extra_raw[key]], axis=0)[order][None].astype(np.float32)
                for key in ("j", "b", "h")
            ]
            score468 = self._score_468(raw16, times, sequence[None])

            seen = self._dip_state["seen"]
            scores = (1 - self._blend_weight) * base._calibrate(score432, seen)
            scores += self._blend_weight * base._calibrate(score468, seen)
        return self._format_result(scores)

