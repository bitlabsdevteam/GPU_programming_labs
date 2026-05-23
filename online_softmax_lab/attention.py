from __future__ import annotations

import math

import torch
import torch.nn as nn

from .online_softmax import stable_softmax, streamed_attention


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float, bias: bool, online_softmax_block_size: int):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.online_softmax_block_size = online_softmax_block_size

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, channels = x.shape
        x = x.view(bsz, seq_len, self.n_head, self.head_dim)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_head, seq_len, head_dim = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, n_head * head_dim)

    def _naive_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        query_positions: torch.Tensor,
    ) -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        key_positions = torch.arange(k.size(-2), device=q.device)
        illegal = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
        scores = scores.masked_fill(illegal.view(1, 1, q.size(-2), k.size(-2)), float("-inf"))
        weights = stable_softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        return torch.matmul(weights, v)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_backend: str,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(qkv.size(-1) // 3, dim=-1)

        # Queries always correspond to the tokens in `x`, which is either:
        # - the whole prompt during prefill, or
        # - the newest token(s) during decode.
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.size(-2)

            # Decode extends the cache by appending the freshly projected K/V
            # tensors for the new token to the stored prompt/history tensors.
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)

        # Query rows need absolute positions so the causal mask can distinguish
        # "prompt token 5 attending to prompt token 8" from "decode token 129
        # attending over a cache of length 129".
        query_positions = past_len + torch.arange(seq_len, device=x.device)

        if attention_backend == "naive":
            y = self._naive_attention(q, k, v, query_positions=query_positions)
        elif attention_backend == "online":
            y = streamed_attention(
                q,
                k,
                v,
                causal=True,
                query_positions=query_positions,
                block_size=self.online_softmax_block_size,
            )
        else:
            raise ValueError(f"unknown attention backend: {attention_backend}")

        y = self._merge_heads(y)
        y = self.c_proj(y)
        y = self.resid_dropout(y)

        # Returning the concatenated K/V tensors makes the prefill/decode split
        # explicit for callers: the next token can reuse this history directly.
        new_kv = (k, v) if use_cache else None
        return y, new_kv
