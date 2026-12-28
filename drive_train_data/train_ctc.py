"""Train a CNN-BiGRU + CTC model for continuous VSL sentence recognition.

Synthesizes long gesture sequences by concatenating isolated feature clips from
`drive_train_data/features/` and trains a CTC model to decode them into a
single Vietnamese sentence.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def load_metadata(csv_path: Path, features_dir: Path) -> list[tuple[Path, list[str]]]:
    samples: list[tuple[Path, list[str]]] = []
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fpath = features_dir / row["feature_file"]
            if not fpath.is_file():
                continue
            words = normalize_text(row["label"]).split()
            if words:
                samples.append((fpath, words))
    return samples


def build_vocab(samples: list[tuple[Path, list[str]]]) -> dict[str, int]:
    vocab: dict[str, int] = {"<blank>": 0}
    for _, words in samples:
        for w in words:
            if w not in vocab:
                vocab[w] = len(vocab)
    return vocab


class ContinuousVSLDataset(Dataset):
    """Synthesizes long continuous sign sequences from isolated clips."""

    def __init__(
        self,
        samples: list[tuple[Path, list[str]]],
        vocab: dict[str, int],
        num_sequences: int = 2000,
        min_clips: int = 1,
        max_clips: int = 5,
        seed: int = 42,
    ):
        self.samples = samples
        self.vocab = vocab
        self.num_sequences = num_sequences
        self.min_clips = min_clips
        self.max_clips = max_clips
        self.rng = random.Random(seed)
        # Preload features into memory for fast CPU training (~1445 * 32 * 96 * 4B ≈ 17 MB)
        self.cache: dict[Path, np.ndarray] = {
            p: np.load(p).astype(np.float32) for p, _ in samples
        }

    def __len__(self) -> int:
        return self.num_sequences

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.rng.randint(self.min_clips, self.max_clips)
        chosen = self.rng.choices(self.samples, k=k)
        seq_parts: list[np.ndarray] = []
        target_ids: list[int] = []
        for path, words in chosen:
            feat = self.cache[path]
            # Temporal speed augmentation (0.75x - 2.0x) so CTC handles real-world speeds
            scale = self.rng.uniform(0.75, 2.0)
            new_t = max(16, int(round(feat.shape[0] * scale)))
            if new_t != feat.shape[0]:
                idx_f = np.linspace(0, feat.shape[0] - 1, new_t, dtype=np.float32)
                feat = np.stack(
                    [np.interp(idx_f, np.arange(feat.shape[0]), feat[:, c]) for c in range(feat.shape[1])],
                    axis=1,
                ).astype(np.float32)
            seq_parts.append(feat)
            target_ids.extend(self.vocab[w] for w in words)
        seq = np.concatenate(seq_parts, axis=0)  # (T, 96)
        return torch.from_numpy(seq), torch.tensor(target_ids, dtype=torch.long)


def ctc_collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, targets = zip(*batch)
    input_lengths = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)
    target_lengths = torch.tensor([t.size(0) for t in targets], dtype=torch.long)
    max_t = int(input_lengths.max().item())
    feat_dim = seqs[0].size(1)
    padded_seqs = torch.zeros(len(seqs), max_t, feat_dim, dtype=torch.float32)
    for i, s in enumerate(seqs):
        padded_seqs[i, : s.size(0)] = s
    concat_targets = torch.cat(targets, dim=0)
    return padded_seqs, concat_targets, input_lengths, target_lengths


class CNNBiGRUCTC(nn.Module):
    """CNN-1D + 2-layer BiGRU + Linear CTC head."""

    def __init__(
        self,
        input_dim: int = 96,
        vocab_size: int = 1000,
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
        # x: (B, T, 96) -> log_probs: (T, B, vocab_size)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        logits = self.head(h)
        return torch.log_softmax(logits, dim=-1).transpose(0, 1)


def greedy_ctc_decode(log_probs: torch.Tensor, id_to_word: dict[int, str]) -> list[str]:
    """Decode (T, B, V) log_probs into a list of sentences."""
    preds = log_probs.argmax(dim=-1).transpose(0, 1)  # (B, T)
    sentences: list[str] = []
    for seq in preds:
        words: list[str] = []
        prev = -1
        for idx in seq.tolist():
            if idx != 0 and idx != prev:
                words.append(id_to_word.get(idx, ""))
            prev = idx
        sentences.append(" ".join(w for w in words if w))
    return sentences


def train(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    samples = load_metadata(data_dir / "metadata.csv", data_dir / "features")
    if not samples:
        raise RuntimeError("Không tìm thấy dữ liệu trong metadata.csv / features/")

    vocab = build_vocab(samples)
    id_to_word = {v: k for k, v in vocab.items()}
    vocab_path = data_dir / "ctc_vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    dataset = ContinuousVSLDataset(
        samples=samples,
        vocab=vocab,
        num_sequences=args.num_sequences,
        min_clips=args.min_clips,
        max_clips=args.max_clips,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=ctc_collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNBiGRUCTC(input_dim=96, vocab_size=len(vocab)).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"Loaded {len(samples)} clips | Vocab size: {len(vocab)} | Device: {device}")
    best_loss = float("inf")
    ckpt_path = data_dir / "vsl_ctc_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, targets, in_lens, tgt_lens in loader:
            x = x.to(device)
            targets = targets.to(device)
            in_lens = in_lens.to(device)
            tgt_lens = tgt_lens.to(device)

            optimizer.zero_grad()
            log_probs = model(x)
            loss = criterion(log_probs, targets, in_lens, tgt_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(loader))
        print(f"Epoch {epoch}/{args.epochs} - CTC Loss: {avg_loss:.4f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab_size": len(vocab),
                    "input_dim": 96,
                },
                ckpt_path,
            )

    # Quick sample decode
    model.eval()
    with torch.no_grad():
        x, _, _, _ = next(iter(loader))
        decoded = greedy_ctc_decode(model(x[:2].to(device)), id_to_word)
        print("Sample decoded:", decoded)
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved vocab: {vocab_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VSL CTC continuous sentence model")
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-sequences", type=int, default=2000)
    parser.add_argument("--min-clips", type=int, default=1)
    parser.add_argument("--max-clips", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
