"""Extract features from dataset_splits/{train,val,test} and train/eval CTC model."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import unicodedata
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Demo_Web_VSL_468"))
import infer as base  # noqa: E402


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def extract_split_features(splits_dir: Path) -> dict[str, list[tuple[Path, list[str]]]]:
    manifest = splits_dir / "manifest.csv"
    feat_root = splits_dir / "features"
    for s in ("train", "val", "test"):
        (feat_root / s).mkdir(parents=True, exist_ok=True)

    models_dir = ROOT / "Demo_Web_VSL_468" / "models"
    hand_det = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "hand_landmarker.task")),
            num_hands=2,
        )
    )
    pose_det = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "pose_landmarker_lite.task")),
        )
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    by_split: dict[str, list[tuple[Path, list[str]]]] = {"train": [], "val": [], "test": []}
    with open(manifest, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    for idx, row in enumerate(rows):
        split = row["split"]
        fname = row["file"]
        words = normalize_text(row["label"]).split()
        if not words or split not in by_split:
            continue
        npy_path = feat_root / split / (Path(fname).stem + ".npy")
        if not npy_path.is_file():
            mp4_path = splits_dir / split / fname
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
                seq[i] = base._extract_96_frame_features(hand_det.detect(img), pose_det.detect(img))
            np.save(npy_path, seq)
        by_split[split].append((npy_path, words))
        if (idx + 1) % 500 == 0:
            print(f"Extracted/verified {idx + 1}/{len(rows)}")
    return by_split


class SplitCTCDataset(Dataset):
    def __init__(self, samples, vocab, num_sequences=2000, min_clips=1, max_clips=4, seed=42):
        self.samples = samples
        self.vocab = vocab
        self.num_sequences = num_sequences
        self.min_clips = min_clips
        self.max_clips = max_clips
        self.rng = random.Random(seed)
        self.cache = {p: np.load(p).astype(np.float32) for p, _ in samples}

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, idx):
        k = self.rng.randint(self.min_clips, self.max_clips)
        chosen = self.rng.choices(self.samples, k=k)
        seq_parts, target_ids = [], []
        for p, words in chosen:
            seq_parts.append(self.cache[p])
            target_ids.extend(self.vocab[w] for w in words)
        return torch.from_numpy(np.concatenate(seq_parts, axis=0)), torch.tensor(target_ids, dtype=torch.long)


def collate_fn(batch):
    seqs, targets = zip(*batch)
    in_lens = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)
    tgt_lens = torch.tensor([t.size(0) for t in targets], dtype=torch.long)
    padded = torch.zeros(len(seqs), int(in_lens.max()), seqs[0].size(1), dtype=torch.float32)
    for i, s in enumerate(seqs):
        padded[i, : s.size(0)] = s
    return padded, torch.cat(targets), in_lens, tgt_lens


class CNNBiGRUCTC(nn.Module):
    def __init__(self, input_dim=96, vocab_size=1673, cnn_dim=128, hidden_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, cnn_dim, 3, padding=1),
            nn.BatchNorm1d(cnn_dim),
            nn.ReLU(),
            nn.Conv1d(cnn_dim, cnn_dim, 3, padding=1),
            nn.BatchNorm1d(cnn_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(cnn_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        return torch.log_softmax(self.head(h), dim=-1).transpose(0, 1)


@torch.no_grad()
def eval_loss(model, loader, criterion, device):
    model.eval()
    tot = 0.0
    for x, targets, in_lens, tgt_lens in loader:
        loss = criterion(model(x.to(device)), targets.to(device), in_lens.to(device), tgt_lens.to(device))
        tot += float(loss.item())
    return tot / max(1, len(loader))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    data_dir = ROOT / "drive_train_data"
    by_split = extract_split_features(data_dir / "dataset_splits")
    print({k: len(v) for k, v in by_split.items()})

    vocab = {"<blank>": 0}
    for s in by_split.values():
        for _, words in s:
            for w in words:
                if w not in vocab:
                    vocab[w] = len(vocab)
    with open(data_dir / "ctc_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    tr_ds = SplitCTCDataset(by_split["train"], vocab, num_sequences=3000, seed=42)
    va_ds = SplitCTCDataset(by_split["val"], vocab, num_sequences=600, seed=43)
    te_ds = SplitCTCDataset(by_split["test"], vocab, num_sequences=400, seed=44)

    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    te_ld = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNBiGRUCTC(96, len(vocab)).to(device)
    crit = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_tot = 0.0
        for x, targets, in_lens, tgt_lens in tr_ld:
            opt.zero_grad()
            loss = crit(model(x.to(device)), targets.to(device), in_lens.to(device), tgt_lens.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_tot += float(loss.item())
        val_l = eval_loss(model, va_ld, crit, device)
        print(f"Epoch {ep}/{args.epochs} | Train Loss: {tr_tot/len(tr_ld):.4f} | Val Loss: {val_l:.4f}")
        if val_l < best_val:
            best_val = val_l
            torch.save({"model_state": model.state_dict(), "vocab_size": len(vocab), "input_dim": 96}, data_dir / "vsl_ctc_best.pt")

    test_l = eval_loss(model, te_ld, crit, device)
    print(f"Done! Best Val Loss: {best_val:.4f} | Test Loss: {test_l:.4f}")


if __name__ == "__main__":
    main()
