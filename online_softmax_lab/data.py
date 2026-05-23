from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .tokenizer import SimpleTokenizer


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def train_val_split(text: str, train_ratio: float = 0.9) -> tuple[str, str]:
    split = int(len(text) * train_ratio)
    return text[:split], text[split:]


class NextTokenDataset(Dataset):
    def __init__(self, token_ids: list[int], seq_len: int):
        if len(token_ids) <= seq_len:
            raise ValueError("token sequence must be longer than seq_len")
        self.token_ids = token_ids
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.token_ids) - self.seq_len

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.token_ids[index : index + self.seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def build_datasets(
    train_text_path: str | Path,
    seq_len: int,
    vocab_size: int | None = None,
) -> tuple[SimpleTokenizer, NextTokenDataset, NextTokenDataset]:
    full_text = read_text(train_text_path)
    train_text, val_text = train_val_split(full_text)
    tokenizer = SimpleTokenizer.build_from_text(train_text, vocab_size=vocab_size)
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    return tokenizer, NextTokenDataset(train_ids, seq_len), NextTokenDataset(val_ids, seq_len)

