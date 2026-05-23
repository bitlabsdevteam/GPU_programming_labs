from __future__ import annotations

import json
import re
from pathlib import Path


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class SimpleTokenizer:
    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    def __init__(self, token_to_id: dict[str, int]):
        self.token_to_id = token_to_id
        self.id_to_token = {idx: token for token, idx in token_to_id.items()}

        self.pad_id = self.token_to_id[self.PAD]
        self.bos_id = self.token_to_id[self.BOS]
        self.eos_id = self.token_to_id[self.EOS]
        self.unk_id = self.token_to_id[self.UNK]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_PATTERN.findall(text.lower())

    @classmethod
    def build_from_text(cls, text: str, vocab_size: int | None = None) -> "SimpleTokenizer":
        counts: dict[str, int] = {}
        for token in cls.tokenize(text):
            counts[token] = counts.get(token, 0) + 1

        specials = [cls.PAD, cls.BOS, cls.EOS, cls.UNK]
        tokens = sorted(counts, key=lambda item: (-counts[item], item))
        if vocab_size is not None:
            tokens = tokens[: max(0, vocab_size - len(specials))]

        vocab = {token: idx for idx, token in enumerate(specials + tokens)}
        return cls(vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        tokens = self.tokenize(text)
        ids = [self.token_to_id.get(token, self.unk_id) for token in tokens]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        pieces: list[str] = []
        for idx in ids:
            token = self.id_to_token.get(int(idx), self.UNK)
            if skip_special_tokens and token in {self.PAD, self.BOS, self.EOS, self.UNK}:
                continue
            pieces.append(token)

        if not pieces:
            return ""

        text = " ".join(pieces)
        text = re.sub(r"\s+([,.;:!?])", r"\1", text)
        return text

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(self.token_to_id, handle, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "SimpleTokenizer":
        with Path(path).open("r", encoding="utf-8") as handle:
            token_to_id = json.load(handle)
        return cls(token_to_id)

