from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F


class GPT2ConfigLike(Protocol):
    vocab_size: int
    block_size: int
    n_layer: int
    n_embd: int
    dropout: float
    bias: bool


class GPT2MLP(nn.Module):
    """
    Shared GPT-2 feed-forward block used by the repo's different study folders.

    The surrounding attention/runtime behavior can vary by folder, but the MLP
    shape stays the standard GPT-2 pattern:

    n_embd -> 4 * n_embd -> n_embd
    """

    def __init__(self, n_embd: int, dropout: float, bias: bool, activation: str = "gelu"):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=bias)
        self.activation = activation
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        if self.activation == "gelu":
            x = self.gelu(x)
        elif self.activation == "gelu_new":
            x = F.gelu(x, approximate="tanh")
        else:
            raise ValueError(f"unknown MLP activation: {self.activation}")
        x = self.c_proj(x)
        return self.dropout(x)


class GPT2TransformerBase(nn.Module):
    """
    Shared GPT-2 decoder skeleton.

    Folder-specific modules provide their own attention logic and block
    execution details, but pre-training and inference still rely on the same
    core architecture pieces:

    - token embeddings
    - position embeddings
    - decoder block stack
    - final layer norm
    - tied LM head
    """

    def __init__(self, config: GPT2ConfigLike, *, block_factory: Callable[[int], nn.Module]):
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([block_factory(layer_idx) for layer_idx in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def validate_input_window(self, input_ids: torch.Tensor, *, past_len: int = 0) -> None:
        seq_len = input_ids.size(1)
        if past_len + seq_len > self.config.block_size:
            if past_len:
                raise ValueError("past sequence length plus current sequence length exceeds model block_size")
            raise ValueError("sequence length exceeds model block_size")

    def build_position_ids(self, input_ids: torch.Tensor, *, past_len: int = 0) -> torch.Tensor:
        seq_len = input_ids.size(1)
        return torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0)

    def embed_inputs(self, input_ids: torch.Tensor, *, past_len: int = 0) -> torch.Tensor:
        positions = self.build_position_ids(input_ids, past_len=past_len)
        return self.drop(self.wte(input_ids) + self.wpe(positions))

    def finalize_logits(
        self,
        x: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
