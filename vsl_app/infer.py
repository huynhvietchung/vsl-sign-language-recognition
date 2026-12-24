"""Module suy luận nhận diện ký hiệu VSL bản 432 (đóng gói chạy local trên laptop).

Đóng gói đầy đủ quy trình từ ``VSL_DIP_Thu_400.ipynb`` và ``extract_features.ipynb``:
- Nhận danh sách khung hình BGR gốc ``list[np.ndarray]`` (``uint8``, ``(H, W, 3)``) từ ``capture.py``.
- Nhánh 1 (bản 349): lấy mẫu đều 32 khung -> Gaussian 5x5 -> CLAHE (2.0, 8x8) -> RGB ->
  MediaPipe HandLandmarker + PoseLandmarker -> chuỗi ``(32, 96)`` -> CNN+BiGRU ensemble
  (``VSL_Top1.npz``) + Mạng học khoảng cách (``VSL_Khoang_cach.npz``).
- Nhánh 2 (DIP bổ sung lên bản 432): lấy 8 khung từ 8%..92% -> resize cạnh dài 512 ->
  MediaPipe Holistic + HOG 32x32 -> PCA 48 chiều + LDA + CNN-BiGRU (``VSL_DIP_du_lieu.zip``).
- Trả về đúng giao ước trong ``KE_HOACH_CAI_TIEN_VSL.md``:
  - ``{"status": "ok", "suggestions": [(tu_tieng_viet, diem), ...]}`` (tối đa 5 gợi ý)
  - ``{"status": "uncertain", "suggestions": []}`` (chênh lệch điểm dưới ngưỡng -> mời ký lại)
  - ``{"status": "invalid_clip", "suggestions": []}`` (clip rỗng / không thấy tay)
"""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import threading
from typing import Any, Optional, Sequence
import zipfile

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"

# Ngưỡng chênh điểm Top-1 - Top-2 đã chốt trên validation trong VSL_DIP_Thu_400.ipynb
THRESHOLD_349 = 1.8496742248535156
THRESHOLD_349_GHEP_CAU = 0.80
THRESHOLD_432_GOC = 0.3799576759338379
THRESHOLD_432_GAN_85 = 0.4349672794342041
THRESHOLD_432_GHEP_CAU = 0.16

BODY_IDS = (0, 11, 12, 13, 14)
ENSEMBLE_SEEDS = (888, 222, 77)


class ModelLoadError(RuntimeError):
    """Lỗi kỹ thuật khi thiếu hoặc không nạp được tệp mô hình / thư viện."""


# ---------------------------------------------------------------------------
# Kiến trúc mạng & đặc trưng bản 349 (trích nguyên từ VSL_DIP_Thu_400.ipynb)
# ---------------------------------------------------------------------------

def _gom_doan(f: np.ndarray, co_tay: np.ndarray, so_doan: int) -> np.ndarray:
    n = len(f)
    dem = co_tay.sum(1).astype(int)
    thu_tu = np.argsort(-co_tay, axis=1, kind="stable")
    moc = np.maximum(dem - 1, 0)[:, None] * np.linspace(0, 1, so_doan * 4)
    trai = moc.astype(int)
    phai = np.minimum(trai + 1, 31)
    w = (moc - trai).astype(np.float32)[..., None]
    r = np.arange(n)[:, None]
    noi_suy = (1 - w) * f[r, thu_tu[r, trai]] + w * f[r, thu_tu[r, phai]]
    ket_qua = noi_suy.reshape(n, so_doan, 4, -1).mean(2)
    ket_qua[dem == 0] = 0
    return ket_qua


def _dac_trung(x: np.ndarray, so_doan: int = 4) -> list[np.ndarray]:
    n = len(x)
    tay = x[:, :, :84].reshape(n, 32, 2, 21, 2).copy()
    co_tay = (x[:, :, 94:96] > 0.5).astype(np.float32)
    khuyu = x[:, :, 90:94].clip(-2, 2)

    for i, dem in enumerate(co_tay.sum(1)):
        chinh = int(dem.argmax())
        phu = 1 - chinh
        if dem[chinh] < 4 or dem[phu] > 0.5 * dem[chinh]:
            continue
        if (co_tay[i].sum(1) > 1).any():
            continue
        doi_ben = co_tay[i, :, phu] > 0
        tay[i, doi_ben, chinh] = tay[i, doi_ben, phu]
        tay[i, doi_ben, phu] = 0
        co_tay[i, doi_ben, chinh] = 1
        co_tay[i, doi_ben, phu] = 0

    goc = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
    dot = tay[:, :, :, 1:] - tay[:, :, :, goc]
    dai = np.linalg.norm(dot, axis=-1)
    co = np.maximum(dai.sum(-1), 1e-6)[..., None, None]
    huong = dot / np.maximum(dai[..., None], co * 0.025)
    diem = (tay - tay[:, :, :, :1]) / co
    dau = diem[:, :, :, [4, 8, 12, 16, 20], :]
    khoang_cach = np.linalg.norm(dau[..., None, :] - diem[:, :, :, None, :, :], axis=-1)
    a = [4, 8, 12, 16, 20, 8, 12, 16, 20, 8, 12, 16, 20, 8, 12, 16, 20, 4]
    b = [0, 0, 0, 0, 0, 4, 4, 4, 4, 5, 9, 13, 17, 12, 16, 20, 8, 5]
    dang_ngon = np.linalg.norm(diem[:, :, :, a] - diem[:, :, :, b], axis=-1)
    vi_tri = np.concatenate([tay[:, :, :, 0], tay.mean(3)], axis=-1).clip(-2, 2)

    nhom = []
    for f in (huong, dang_ngon, vi_tri, khoang_cach):
        f = f.reshape(n, 32, 2, -1)
        hai_ben = [_gom_doan(f[:, :, j], co_tay[:, :, j], so_doan) for j in (0, 1)]
        nhom.append(np.concatenate(hai_ben, axis=-1).reshape(n, -1))
    nhom.append(_gom_doan(khuyu, co_tay.max(-1), so_doan).reshape(n, -1))
    return nhom


def _sua_tay(X: np.ndarray) -> np.ndarray:
    x = X.copy()
    tay = x[:, :, :84].reshape(len(x), 32, 2, 21, 2)
    co = x[:, :, 94:96]
    r, t = np.where((co.sum(2) > 1.5) & (tay[:, :, 0, 0, 0] < tay[:, :, 1, 0, 0] - 0.10))
    tay[r, t] = tay[r, t, ::-1]
    for i in range(len(x)):
        doi = co[i].sum(1) > 1.5
        don = np.flatnonzero(co[i].sum(1) == 1)
        if not len(don):
            continue
        if doi.sum() <= 1:
            ben = 0 if co[i, :, 0].sum() > 3 * co[i, :, 1].sum() else 1
            doi_ben = don[co[i, don, ben] == 0]
        else:
            moc = np.flatnonzero(doi)
            gan = moc[np.abs(don[:, None] - moc).argmin(1)]
            ben = co[i, don].argmax(1)
            kc = np.linalg.norm(tay[i, don, ben, None, 0] - tay[i, gan, :, 0], axis=-1)
            j = np.arange(len(don))
            lech = kc[j, ben] - kc[j, 1 - ben]
            doi_ben = don[(lech > 0.30) & (abs(don - gan) <= 4)]
        tay[i, doi_ben] = tay[i, doi_ben, ::-1]
        co[i, doi_ben] = co[i, doi_ben, ::-1]
    return x


def _dong_hoc(X: np.ndarray, t: int = 12) -> list[np.ndarray]:
    x = _sua_tay(X)
    cu = [f.reshape(len(x), t, -1) for f in _dac_trung(x, t)]
    h = x[:, :, :84].reshape(len(x), 32, 2, 21, 2)
    mui = x[:, :, 84:86].clip(-1.5, 1.5)
    co = x[:, :, 94:]

    def gom(m: np.ndarray) -> np.ndarray:
        hai_tay = [_gom_doan(m[:, :, j].reshape(len(x), 32, -1), co[:, :, j], t) for j in range(2)]
        return np.concatenate(hai_tay, axis=-1)

    tam = h[:, :, :, [0, 5, 9, 13, 17]].mean(3)
    vi_tri = gom((tam - mui[:, :, None, :]).clip(-2, 2))
    ngon = gom((h[:, :, :, [4, 8, 12, 16, 20]] - h[:, :, :, :1]).clip(-1, 1))
    quy_dao = np.concatenate((cu[2], cu[4]), 2)
    lech = quy_dao - np.mean(quy_dao, axis=1, keepdims=True)
    thay_doi = np.gradient(quy_dao, axis=1)
    return cu + [vi_tri, ngon, lech, thay_doi]


def _chuan_moi(fs: Sequence[np.ndarray], hs: Sequence[tuple[np.ndarray, np.ndarray]]) -> torch.Tensor:
    ket_qua = []
    for f, (tb, sd) in zip(fs, hs):
        z = np.clip((f - tb) / sd, -4, 4) * (32 / f.shape[-1]) ** 0.5
        ket_qua.append(z)
    return torch.from_numpy(np.concatenate(ket_qua, 2)).float()


class CNN_GRU(nn.Module):
    def __init__(self, dau_vao: int, so_tu: int) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(dau_vao, 160, 1, bias=False),
            nn.BatchNorm1d(160),
            nn.GELU(),
            nn.Dropout1d(0.25),
            nn.Conv1d(160, 160, 3, padding=1, bias=False),
            nn.BatchNorm1d(160),
            nn.GELU(),
            nn.Dropout1d(0.25),
        )
        self.gru = nn.GRU(160, 96, batch_first=True, bidirectional=True)
        self.chuan = nn.BatchNorm1d(384)
        self.phan_loai = nn.Linear(384, so_tu, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        chuoi, _ = self.gru(h)
        tom_tat = torch.cat([chuoi.mean(1), chuoi.amax(1)], dim=1)
        z = F.normalize(self.chuan(tom_tat))
        return 20 * F.linear(z, F.normalize(self.phan_loai.weight))


class MangKhoangCach(CNN_GRU):
    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        return F.normalize(self.chuan(torch.cat([h.mean(1), h.amax(1)], 1)))


# ---------------------------------------------------------------------------
# Đặc trưng & chấm điểm nhánh DIP (HOG + PCA + LDA + CNN-BiGRU, bản 432)
# ---------------------------------------------------------------------------

def _make_dip_groups(data: Sequence[np.ndarray], pca: tuple[np.ndarray, np.ndarray]) -> list[np.ndarray]:
    j, b, h = data
    n, t = j.shape[:2]
    seen = np.any(j != 0, axis=(3, 4))
    valid = b.any((2, 3))

    def interpolate(f: np.ndarray, yes: np.ndarray) -> np.ndarray:
        f = f.reshape(n, t, -1)
        o = np.zeros_like(f)
        grid = np.arange(t)
        for i in range(n):
            k = np.flatnonzero(yes[i])
            if k.size:
                ix = np.searchsorted(k, grid).clip(0, len(k) - 1)
                left = k[(ix - 1).clip(0)]
                right = k[ix]
                weight = np.clip((grid - left) / np.maximum(1, right - left), 0, 1)[:, None]
                o[i] = f[i, left] + weight * (f[i, right] - f[i, left])
        return o

    b = interpolate(b.clip(-3, 3), valid).reshape(n, t, 15, 3)
    shoulder = b[:, :, 1:3]
    wrists = b[:, :, 5:7]
    elbows = b[:, :, 3:5]
    face = b[:, :, 0:1]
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
        q = j[:, :, side]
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
        pos = q[:, :, [0, 5, 9, 13, 17], :2].mean(2)
        pos = np.where(keep[:, :, None], pos, wrists[:, :, side, :2])
        hv = (h[:, :, side] - pca[0]) @ pca[1]
        hv *= h[:, :, side].any(-1, keepdims=True)
        for bucket, v in zip(
            sides,
            (interpolate(finger, keep), interpolate(direction, keep), interpolate(distances, keep), pos, hv),
        ):
            bucket.append(v)
    for a in sides:
        groups.append(np.concatenate(a, axis=-1).astype(np.float32))
    return groups


def _pooled(fs: Sequence[np.ndarray]) -> np.ndarray:
    out = []
    for a in fs:
        n, _, d = a.shape
        z = np.concatenate(
            [a.reshape(n, 4, 2, d).mean(2), a.mean(1, keepdims=True), a.std(1, keepdims=True)],
            axis=1,
        )
        out.append(z.reshape(n, -1))
    return np.concatenate(out, 1)


def _standardize_dip(
    groups: Sequence[np.ndarray],
    stats: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[np.ndarray]:
    return [
        (np.clip((v - m) / sd, -4, 4) * (24 / v.shape[-1]) ** 0.5).astype(np.float32)
        for v, (m, sd) in zip(groups, stats)
    ]


def _lda_scores(z: np.ndarray, w: np.ndarray, bias: np.ndarray, seen: np.ndarray) -> np.ndarray:
    d = z @ w + bias
    d[:, ~seen] = d[:, seen].min(1, keepdims=True) - 1
    return d


def _calibrate(s: np.ndarray, seen: np.ndarray) -> np.ndarray:
    m = s[:, seen].mean(1, keepdims=True)
    sd = s[:, seen].std(1, keepdims=True)
    return (s - m) / np.maximum(sd, 1e-5)


def _margin_top1_top2(scores: np.ndarray) -> np.ndarray:
    hai_diem = np.partition(scores, -2, axis=1)[:, -2:]
    return hai_diem[:, 1] - hai_diem[:, 0]


def _scores_to_probs(scores_1d: np.ndarray, temperature: float = 1.5) -> np.ndarray:
    scaled = (scores_1d - float(np.max(scores_1d))) * temperature
    exp_s = np.exp(scaled)
    return exp_s / float(np.sum(exp_s))


# ---------------------------------------------------------------------------
# Trích xuất đặc trưng từ danh sách khung hình BGR gốc (capture.py -> infer.py)
# ---------------------------------------------------------------------------

def _is_valid_frame(frame: object) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.dtype == np.uint8
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.shape[0] > 0
        and frame.shape[1] > 0
    )


def _sample_32_rgb_for_tasks(frames_bgr: Sequence[np.ndarray], clahe: cv2.CLAHE) -> list[np.ndarray]:
    """Lấy đều 32 khung + Gaussian 5x5 + CLAHE kênh L + chuyển RGB (khớp extract_features.ipynb)."""
    total = len(frames_bgr)
    out: list[np.ndarray] = []
    for k in range(32):
        idx = int(k * (total - 1) / 31)
        img = cv2.GaussianBlur(frames_bgr[idx], (5, 5), 0)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        rgb = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2RGB)
        out.append(rgb)
    return out


def _sample_8_bgr_for_dip(frames_bgr: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Lấy 8 khung trải từ 8% đến 92% thời lượng và resize cạnh dài về 512 (khớp vsl_dip_video.py)."""
    total = len(frames_bgr)
    indices = np.rint(np.linspace(0.08, 0.92, 8) * (total - 1)).astype(int)
    out: list[np.ndarray] = []
    for idx in indices:
        bgr = frames_bgr[int(idx)]
        h, w = bgr.shape[:2]
        h2 = max(1, round(512 * h / max(w, h)))
        w2 = max(1, round(512 * w / max(w, h)))
        out.append(cv2.resize(bgr, (w2, h2), interpolation=cv2.INTER_AREA))
    return out


def _extract_96_frame_features(hand_res: Any, pose_res: Any) -> np.ndarray:
    feat = np.zeros(96, dtype=np.float32)
    cx, cy, scale = 0.0, 0.0, 1.0

    if pose_res.pose_landmarks:
        p = pose_res.pose_landmarks[0]
        cx = (p[11].x + p[12].x) / 2
        cy = (p[11].y + p[12].y) / 2
        dist = float(np.hypot(p[11].x - p[12].x, p[11].y - p[12].y))
        if dist > 1e-6:
            scale = dist
        for i, idx in enumerate(BODY_IDS):
            feat[84 + i * 2] = (p[idx].x - cx) / scale
            feat[84 + i * 2 + 1] = (p[idx].y - cy) / scale

    if hand_res.hand_landmarks:
        for h_idx, hand_lms in enumerate(hand_res.hand_landmarks):
            side = hand_res.handedness[h_idx][0].category_name
            if side == "Left":
                feat[94] = 1.0
                offset = 0
            else:
                feat[95] = 1.0
                offset = 42
            for i, lm in enumerate(hand_lms):
                feat[offset + i * 2] = (lm.x - cx) / scale
                feat[offset + i * 2 + 1] = (lm.y - cy) / scale

    return feat


def _extract_dip_features(frames_8_bgr: Sequence[np.ndarray], holistic: Any, hog: cv2.HOGDescriptor) -> dict[str, np.ndarray]:
    """Trích mốc tay, thân và HOG 32x32 cho 8 khung hình (khớp hoàn toàn vsl_dip_video.py)."""
    joints = np.zeros((8, 2, 21, 3), np.float32)
    body = np.zeros((8, 15, 3), np.float32)
    desc = np.zeros((8, 2, 324), np.float32)

    for t, im in enumerate(frames_8_bgr):
        h, w = im.shape[:2]
        r = holistic.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        if r.pose_landmarks is None:
            continue

        def xyz(lms: Any) -> np.ndarray:
            return np.array([(lm.x * w, lm.y * h, lm.z * w) for lm in lms.landmark], dtype=np.float32)

        p = xyz(r.pose_landmarks)
        origin = (p[11] + p[12]) / 2
        scale = max(float(np.linalg.norm(p[11, :2] - p[12, :2])), 12.0)
        body[t] = (p[[0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]] - origin) / scale

        for j, lms in enumerate((r.left_hand_landmarks, r.right_hand_landmarks)):
            if lms is not None:
                q = xyz(lms)
                joints[t, j, :, :2] = (q[:, :2] - origin[:2]) / scale
                joints[t, j, :, 2] = (q[:, 2] - q[0, 2]) / scale
                lo = q[:, :2].min(0)
                hi = q[:, :2].max(0)
                center = (hi + lo) / 2
                side = float(np.clip(1.35 * max(hi - lo), 0.20 * scale, 1.40 * scale))
            else:
                center = p[[15 + j, 17 + j, 19 + j, 21 + j], :2].mean(0)
                side = 0.57 * scale

            side_i = max(8, int(round(side)))
            cx_f, cy_f = float(center[0]), float(center[1])
            if not (0 <= cx_f < w and 0 <= cy_f < h):
                continue
            roi = cv2.getRectSubPix(im, (side_i, side_i), (cx_f, cy_f))
            gray = cv2.cvtColor(cv2.resize(roi, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            desc[t, j] = hog.compute(gray).ravel()

    return {"j": joints, "b": body, "h": desc.astype(np.float16)}


# ---------------------------------------------------------------------------
# Lớp suy luận chính (nạp 1 lần khi khởi động ứng dụng)
# ---------------------------------------------------------------------------

class VSLPredictor:
    """Bộ nhận diện ký hiệu VSL bản 432 (hoặc bản 349 dự phòng) chạy local trên CPU."""

    def __init__(
        self,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        *,
        mode: str = "gan_85",
        use_dip: bool = True,
        min_hand_frames: int = 4,
        top_k: int = 5,
        init_detectors: bool = True,
    ) -> None:
        """Khởi tạo và nạp toàn bộ trọng số mô hình một lần duy nhất.

        Args:
            models_dir: Thư mục chứa ``VSL_Top1.npz``, ``VSL_Khoang_cach.npz``,
                ``VSL_DIP_du_lieu.zip``, ``label_map.json``, ``hand_landmarker.task``
                và ``pose_landmarker_lite.task``.
            mode: Chế độ ngưỡng từ chối: ``"gan_85"`` (mặc định, ~84.9% đúng khi hiện),
                ``"goc"`` (hiện chữ thường xuyên hơn), hoặc ``"luon_hien"`` (luôn trả Top-5).
            use_dip: Bật nhánh DIP (HOG + PCA + LDA + CNN-BiGRU, bản 432). Nếu False chạy bản 349.
            min_hand_frames: Số khung hình tối thiểu (trên 32) phải phát hiện thấy tay; ít hơn -> ``invalid_clip``.
            top_k: Số gợi ý tối đa trả về (mặc định 5).
            init_detectors: Nếu False, chỉ nạp trọng số mạng (dùng cho test trên đặc trưng sẵn).
        """
        if mode not in ("ghep_cau", "gan_85", "goc", "luon_hien"):
            raise ValueError("mode phải thuộc ('ghep_cau', 'gan_85', 'goc', 'luon_hien').")

        torch.set_num_threads(3)
        self.models_dir = Path(models_dir)
        self.mode = mode
        self.min_hand_frames = min_hand_frames
        self.top_k = top_k
        self._lock = threading.Lock()

        # 1. Nạp bảng nhãn 447 từ tiếng Việt
        top1_path = self.models_dir / "VSL_Top1.npz"
        kc_path = self.models_dir / "VSL_Khoang_cach.npz"
        dip_zip_path = self.models_dir / "VSL_DIP_du_lieu.zip"
        label_map_path = self.models_dir / "label_map.json"

        for required in (top1_path, kc_path):
            if not required.is_file():
                raise ModelLoadError(
                    f"Thiếu tệp trọng số bắt buộc: {required}. "
                    "Hãy tải VSL_Top1.npz và VSL_Khoang_cach.npz từ Google Drive đặt vào thư mục models/."
                )

        # 2. Nạp nhánh 349 (CNN+BiGRU ensemble + Mạng học khoảng cách)
        try:
            with np.load(top1_path, allow_pickle=False) as w:
                self.labels: list[str] = w["tu"].tolist()
                self._top1_hs = [(w[f"f_tb{i}"], w[f"f_sd{i}"]) for i in range(9)]
                self._top1_dem = torch.from_numpy(w["f_dem"]).clamp(min=1).float()
                self._top1_nets: list[CNN_GRU] = []
                for seed in ENSEMBLE_SEEDS:
                    net = CNN_GRU(386, len(self.labels))
                    net.load_state_dict({k: torch.from_numpy(w[f"f{seed}/{k}"]) for k in net.state_dict()})
                    self._top1_nets.append(net.eval())
        except Exception as exc:
            raise ModelLoadError(f"Không nạp được VSL_Top1.npz: {exc}") from exc

        if label_map_path.is_file():
            lm = json.loads(label_map_path.read_text(encoding="utf-8-sig"))
            expected = [lm[str(i)] for i in range(len(self.labels))]
            if expected != self.labels:
                raise ModelLoadError("Thứ tự nhãn trong label_map.json không khớp với VSL_Top1.npz.")

        try:
            with np.load(kc_path, allow_pickle=False) as w:
                net_kc = MangKhoangCach(386, len(self.labels))
                net_kc.load_state_dict({k: torch.from_numpy(w[k]) for k in net_kc.state_dict()})
                self._kc_net = net_kc.eval()
                self._kc_hs = [(w[f"mu{i}"], w[f"sd{i}"]) for i in range(9)]
                self._kc_lib = torch.from_numpy(w["lib"])
                self._kc_y = torch.from_numpy(w["y"])
                self._kc_mix = float(w["mix"])
        except Exception as exc:
            raise ModelLoadError(f"Không nạp được VSL_Khoang_cach.npz: {exc}") from exc

        # 3. Nạp nhánh DIP (bản 432) nếu bật và có VSL_DIP_du_lieu.zip
        self.dip_enabled = False
        self._dip_weights: dict[str, float] = {}
        self._dip_state: dict[str, np.ndarray] = {}
        self._dip_nets: dict[str, CNN_GRU] = {}

        if use_dip:
            if not dip_zip_path.is_file():
                raise ModelLoadError(
                    f"Thiếu tệp {dip_zip_path} cho mô hình bản 432. "
                    "Hãy tải VSL_DIP_du_lieu.zip đặt vào thư mục models/ (hoặc khởi tạo với use_dip=False để chạy bản 349)."
                )
            try:
                with zipfile.ZipFile(dip_zip_path) as z:
                    selection = json.loads(z.read("selection.json").decode("utf-8"))
                    self._dip_weights = dict(selection["weights"])
                    with np.load(BytesIO(z.read("weights.npz")), allow_pickle=False) as st:
                        self._dip_state = {k: st[k] for k in st.files}

                # Dựng sẵn các mạng CNN_GRU của nhánh DIP 1 lần duy nhất
                for prefix, name in (("pose", "tọa độ"), ("hog", "tọa độ + HOG")):
                    if self._dip_weights.get("CNN " + name, 0.0) > 0:
                        in_ch = int(self._dip_state[f"{prefix}.net.cnn.0.weight"].shape[1])
                        net = CNN_GRU(in_ch, len(self.labels))
                        net.load_state_dict(
                            {k: torch.from_numpy(self._dip_state[f"{prefix}.net.{k}"]) for k in net.state_dict()}
                        )
                        self._dip_nets[prefix] = net.eval()
                self.dip_enabled = True
            except Exception as exc:
                raise ModelLoadError(f"Không nạp được VSL_DIP_du_lieu.zip: {exc}") from exc

        # 4. Nạp MediaPipe detectors 1 lần duy nhất khi chạy với video/webcam
        self._mp = None
        self._hand_detector = None
        self._pose_detector = None
        self._holistic = None
        self._hog = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        if init_detectors:
            self._init_mediapipe()

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except Exception as exc:
            raise ModelLoadError(
                f"Chưa cài đúng mediapipe==0.10.21 ({exc}). Hãy chạy: pip install mediapipe==0.10.21"
            ) from exc

        hand_task = self.models_dir / "hand_landmarker.task"
        pose_task = self.models_dir / "pose_landmarker_lite.task"
        for task_file in (hand_task, pose_task):
            if not task_file.is_file():
                raise ModelLoadError(
                    f"Thiếu tệp MediaPipe {task_file.name} trong {self.models_dir}. "
                    "Hãy chạy lệnh tải hoặc đặt file .task vào thư mục models/."
                )

        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_task)),
            num_hands=2,
        )
        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_task)),
        )
        self._mp = mp
        self._hand_detector = mp_vision.HandLandmarker.create_from_options(hand_opts)
        self._pose_detector = mp_vision.PoseLandmarker.create_from_options(pose_opts)

        if self.dip_enabled:
            if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
                raise ModelLoadError(
                    "Phiên bản MediaPipe hiện tại không hỗ trợ mp.solutions.holistic (cần mediapipe==0.10.21)."
                )
            self._holistic = mp.solutions.holistic.Holistic(
                static_image_mode=True,
                model_complexity=1,
                smooth_landmarks=False,
                min_detection_confidence=0.4,
            )
            self._hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)

    @property
    def active_threshold(self) -> float:
        if self.mode == "luon_hien":
            return -float("inf")
        if not self.dip_enabled:
            return THRESHOLD_349_GHEP_CAU if self.mode == "ghep_cau" else THRESHOLD_349
        if self.mode == "ghep_cau":
            return THRESHOLD_432_GHEP_CAU
        return THRESHOLD_432_GAN_85 if self.mode == "gan_85" else THRESHOLD_432_GOC

    @torch.inference_mode()
    def _score_349(self, seq_batch: np.ndarray) -> np.ndarray:
        f = _dong_hoc(seq_batch)
        z_top1 = _chuan_moi(f, self._top1_hs)
        diem_top1 = torch.stack([net(z_top1) for net in self._top1_nets]).mean(0)
        nen = (diem_top1 - self._top1_dem.log()).numpy()

        z_kc_in = _chuan_moi(f, self._kc_hs)
        z_emb = self._kc_net.embedding(z_kc_in)
        gan = 20 * F.linear(z_emb, F.normalize(self._kc_net.phan_loai.weight))
        sl = F.one_hot(self._kc_y, len(self.labels)).float()
        dem = sl.sum(0).clamp(min=1)
        sim = ((18 * (z_emb @ self._kc_lib.T)).exp() @ sl / dem).clamp(min=1e-8).log()
        moi = (0.5 * (gan - dem.log()) + 0.5 * sim).numpy()

        return (1.0 - self._kc_mix) * nen + self._kc_mix * moi

    @torch.inference_mode()
    def _score_432(self, seq_batch: np.ndarray, dip_batch: Sequence[np.ndarray]) -> np.ndarray:
        old = self._score_349(seq_batch)
        if not self.dip_enabled:
            return old

        st = self._dip_state
        seen = st["seen"]
        fs = _make_dip_groups(dip_batch, (st["pca_mu"], st["pca_pc"]))
        score = self._dip_weights.get("349", 0.0) * _calibrate(old, seen)

        for prefix, name in (("pose", "tọa độ"), ("hog", "tọa độ + HOG")):
            if not any(self._dip_weights.get(tag + " " + name, 0.0) > 0 for tag in ("CNN", "LDA")):
                continue
            groups = fs if prefix == "hog" else fs[:-1]
            stats = [(st[f"{prefix}.mu{i}"], st[f"{prefix}.sd{i}"]) for i in range(len(groups))]
            f_std = _standardize_dip(groups, stats)
            if self._dip_weights.get("LDA " + name, 0.0) > 0:
                v_lda = _lda_scores(_pooled(f_std), st[f"{prefix}.lda_w"], st[f"{prefix}.lda_b"], seen)
                score = score + self._dip_weights["LDA " + name] * _calibrate(v_lda, seen)
            if self._dip_weights.get("CNN " + name, 0.0) > 0:
                x = torch.from_numpy(np.concatenate(f_std, 2))
                v_cnn = self._dip_nets[prefix](x).numpy() - st[f"{prefix}.counts"]
                score = score + self._dip_weights["CNN " + name] * _calibrate(v_cnn, seen)

        return score

    def _format_result(self, scores_2d: np.ndarray) -> dict[str, Any]:
        margin = float(_margin_top1_top2(scores_2d)[0])
        if self.mode != "luon_hien" and margin < self.active_threshold:
            return {"status": "uncertain", "suggestions": []}

        scores_1d = scores_2d[0]
        probs = _scores_to_probs(scores_1d)
        top_idx = np.argsort(-scores_1d)[: self.top_k]
        suggestions = [(self.labels[int(i)], round(float(probs[int(i)]), 4)) for i in top_idx]
        return {"status": "ok", "suggestions": suggestions}

    def predict_from_features(
        self,
        sequence_32x96: np.ndarray,
        dip_features: Optional[dict[str, np.ndarray]] = None,
    ) -> dict[str, Any]:
        """Suy luận trực tiếp từ đặc trưng đã trích (dùng để kiểm chứng khớp với notebook)."""
        seq = np.asarray(sequence_32x96, dtype=np.float32)
        if seq.shape != (32, 96) or not np.isfinite(seq).all():
            return {"status": "invalid_clip", "suggestions": []}

        hand_frames = int((seq[:, 94:96] > 0.5).any(axis=1).sum())
        if hand_frames < self.min_hand_frames:
            return {"status": "invalid_clip", "suggestions": []}

        with self._lock:
            if self.dip_enabled and dip_features is not None:
                dd = [np.asarray(dip_features[k], dtype=np.float32)[None] for k in ("j", "b", "h")]
                scores = self._score_432(seq[None], dd)
            else:
                scores = self._score_349(seq[None])

        return self._format_result(scores)

    def predict_clip(self, frames_bgr: Sequence[np.ndarray]) -> dict[str, Any]:
        """Nhận danh sách khung hình BGR gốc của một lượt ký và trả kết quả nhận diện.

        Giao ước:
            - Input: ``frames_bgr`` — list các mảng BGR ``uint8`` ``(H, W, 3)`` theo thứ tự thời gian.
            - Output: ``{"status": "ok"|"uncertain"|"invalid_clip", "suggestions": [(tu, diem), ...]}``.
        """
        if not frames_bgr or not all(_is_valid_frame(f) for f in frames_bgr):
            return {"status": "invalid_clip", "suggestions": []}

        if self._hand_detector is None or self._pose_detector is None:
            raise ModelLoadError("Bộ dò MediaPipe chưa được khởi tạo (init_detectors=False).")

        with self._lock:
            # 1. Trích chuỗi (32, 96) cho nhánh 349
            frames_32_rgb = _sample_32_rgb_for_tasks(frames_bgr, self._clahe)
            seq = np.zeros((32, 96), dtype=np.float32)
            for i, rgb in enumerate(frames_32_rgb):
                mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                hand_res = self._hand_detector.detect(mp_img)
                pose_res = self._pose_detector.detect(mp_img)
                seq[i] = _extract_96_frame_features(hand_res, pose_res)

            hand_frames = int((seq[:, 94:96] > 0.5).any(axis=1).sum())
            if hand_frames < self.min_hand_frames:
                return {"status": "invalid_clip", "suggestions": []}

            # 2. Trích nhánh DIP 8 khung (nếu bật bản 432)
            if self.dip_enabled and self._holistic is not None and self._hog is not None:
                frames_8_bgr = _sample_8_bgr_for_dip(frames_bgr)
                dip_feats = _extract_dip_features(frames_8_bgr, self._holistic, self._hog)
                dd = [dip_feats[k].astype(np.float32)[None] for k in ("j", "b", "h")]
                scores = self._score_432(seq[None], dd)
            else:
                scores = self._score_349(seq[None])

        return self._format_result(scores)

    def close(self) -> None:
        """Giải phóng bộ dò MediaPipe khi đóng ứng dụng."""
        with self._lock:
            for det in (self._hand_detector, self._pose_detector, self._holistic):
                if det is not None:
                    try:
                        det.close()
                    except Exception:
                        pass
            self._hand_detector = None
            self._pose_detector = None
            self._holistic = None

    def __enter__(self) -> "VSLPredictor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# Singleton mặc định phục vụ hàm cấp module predict_clip(frames_bgr)
_default_predictor: Optional[VSLPredictor] = None
_default_lock = threading.Lock()


def load_predictor(
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    *,
    mode: str = "gan_85",
    use_dip: bool = True,
) -> VSLPredictor:
    """Nạp (hoặc nạp lại) bộ suy luận mặc định một lần khi khởi động ứng dụng."""
    global _default_predictor
    with _default_lock:
        if _default_predictor is not None:
            _default_predictor.close()
        _default_predictor = VSLPredictor(models_dir=models_dir, mode=mode, use_dip=use_dip)
        return _default_predictor


def predict_clip(frames_bgr: Sequence[np.ndarray]) -> dict[str, Any]:
    """Hàm chuẩn theo giao ước Chung -> Khôi -> Khoa trong KE_HOACH_CAI_TIEN_VSL.md."""
    global _default_predictor
    with _default_lock:
        if _default_predictor is None:
            _default_predictor = VSLPredictor()
        predictor = _default_predictor
    return predictor.predict_clip(frames_bgr)


def read_video_bgr(video_path: str | Path) -> list[np.ndarray]:
    """Đọc toàn bộ khung hình BGR gốc từ file video .mp4 để thử nghiệm infer.py."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Chạy thử suy luận VSL bản 432 trên một file video .mp4")
    parser.add_argument("video", type=str, help="Đường dẫn tới file video .mp4")
    parser.add_argument("--models-dir", type=str, default=str(DEFAULT_MODELS_DIR), help="Thư mục chứa trọng số")
    parser.add_argument("--mode", choices=("gan_85", "goc", "luon_hien"), default="gan_85", help="Chế độ ngưỡng từ chối")
    args = parser.parse_args()

    t0 = time.perf_counter()
    with VSLPredictor(args.models_dir, mode=args.mode) as pred:
        t_load = time.perf_counter() - t0
        frames = read_video_bgr(args.video)
        t1 = time.perf_counter()
        result = pred.predict_clip(frames)
        t_inf = time.perf_counter() - t1

    print(f"Nạp mô hình: {t_load:.2f}s | Số frame: {len(frames)} | Suy luận: {t_inf:.2f}s")
    print("Kết quả:", result)
