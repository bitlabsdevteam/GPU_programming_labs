from __future__ import annotations

import torch
import torch.nn as nn

from shared.gpt2 import GPT2MLP, GPT2TransformerBase

from .attention import CausalSelfAttention
from .config import GPT2Config


class MLP(GPT2MLP):
    def __init__(self, n_embd: int, dropout: float, bias: bool, activation: str):
        # Keep the activation choice explicit in this lab because the training
        # and inference checkpoints serialize it as part of the GPT-2 config.
        super().__init__(n_embd=n_embd, dropout=dropout, bias=bias, activation=activation)


class Block(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(
            n_embd=config.n_embd,
            n_head=config.n_head,
            dropout=config.dropout,
            bias=config.bias,
            online_softmax_block_size=config.online_softmax_block_size,
        )
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config.n_embd, config.dropout, config.bias, config.mlp_activation)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_backend: str,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, new_kv = self.attn(
            self.ln_1(x),
            attention_backend=attention_backend,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, new_kv


class GPT2LMHeadModel(GPT2TransformerBase):
    def __init__(self, config: GPT2Config):
        super().__init__(config, block_factory=lambda _layer_idx: Block(config))

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        attention_backend: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """
        Forward pass shared by both training and autoregressive inference.

        Inference uses the same function in two distinct regimes:

        - Prefill:
          `past_kv is None` and `input_ids` contains the whole prompt. Every
          block builds fresh K/V tensors for all prompt tokens.

        - Decode:
          `past_kv` already stores the prompt/history cache and `input_ids`
          usually has shape [B, 1]. Each block computes K/V only for that new
          token, concatenates it onto the cached history, and returns the
          extended cache.
        """

        attention_backend = attention_backend or self.config.attention_backend
        past_len = 0 if not past_kv else past_kv[0][0].size(-2)
        self.validate_input_window(input_ids, past_len=past_len)
        x = self.embed_inputs(input_ids, past_len=past_len)

        new_past: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_past = None if past_kv is None else past_kv[idx]
            x, layer_new_past = block(
                x,
                attention_backend=attention_backend,
                past_kv=layer_past,
                use_cache=use_cache,
            )
            if use_cache and layer_new_past is not None:
                # `new_past[idx]` always represents the full history for this
                # layer after the current forward call finishes.
                new_past.append(layer_new_past)

        logits, loss = self.finalize_logits(x, targets=targets)
        return logits, loss, (new_past if use_cache else None)
