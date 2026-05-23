from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from shared.gpt2 import GPT2MLP, GPT2TransformerBase

from .config import GPT2CheckpointConfig
from .monitor import ActivationRecomputeMonitor


VALID_RECOMPUTE_POLICIES = {"none", "mha", "ffn", "both"}


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float, bias: bool):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = n_head
        self.head_dim = n_embd // n_head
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.c_attn(x)
        q, k, v = qkv.split(qkv.size(-1) // 3, dim=-1)

        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        seq_len = x.size(1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask.view(1, 1, seq_len, seq_len), float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        y = torch.matmul(weights, v)
        y = self._merge_heads(y)
        y = self.c_proj(y)
        return self.resid_dropout(y)


class MLP(GPT2MLP):
    def __init__(self, n_embd: int, dropout: float, bias: bool):
        super().__init__(n_embd=n_embd, dropout=dropout, bias=bias, activation="gelu")


class Block(nn.Module):
    def __init__(self, config: GPT2CheckpointConfig, layer_idx: int, monitor: ActivationRecomputeMonitor):
        super().__init__()
        if config.activation_recompute not in VALID_RECOMPUTE_POLICIES:
            raise ValueError(
                f"unknown activation_recompute policy: {config.activation_recompute}. "
                f"expected one of {sorted(VALID_RECOMPUTE_POLICIES)}"
            )

        self.layer_idx = layer_idx
        self.monitor = monitor
        self.activation_recompute = config.activation_recompute
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(
            n_embd=config.n_embd,
            n_head=config.n_head,
            dropout=config.dropout,
            bias=config.bias,
        )
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config.n_embd, config.dropout, config.bias)

    def _should_checkpoint(self, section: str, x: torch.Tensor) -> bool:
        if not self.training or not x.requires_grad:
            return False
        if section == "mha":
            return self.activation_recompute in {"mha", "both"}
        if section == "ffn":
            return self.activation_recompute in {"ffn", "both"}
        raise ValueError(f"unknown checkpoint section: {section}")

    def _attn_residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x)

    def _ffn_residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)

    def _checkpoint_context_fn(self, section: str, shape: tuple[int, ...]):
        def context_fn():
            return (
                self.monitor.checkpoint_forward_context(self.layer_idx, section, shape),
                self.monitor.checkpoint_recompute_context(self.layer_idx, section, shape),
            )

        return context_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_input = self.ln_1(x)
        attn_shape = tuple(attn_input.shape)
        checkpoint_attn = self._should_checkpoint("mha", attn_input)
        self.monitor.set_checkpoint_policy(self.layer_idx, "mha", checkpoint_attn)
        if checkpoint_attn:
            # This trades extra compute during backward for lower saved
            # activation memory. Only the attention branch is recomputed.
            attn_out = checkpoint(
                self._attn_residual,
                attn_input,
                use_reentrant=False,
                context_fn=self._checkpoint_context_fn("mha", attn_shape),
            )
        else:
            self.monitor.record_eager_forward(self.layer_idx, "mha", attn_shape)
            attn_out = self._attn_residual(attn_input)
        x = x + attn_out

        ffn_input = self.ln_2(x)
        ffn_shape = tuple(ffn_input.shape)
        checkpoint_ffn = self._should_checkpoint("ffn", ffn_input)
        self.monitor.set_checkpoint_policy(self.layer_idx, "ffn", checkpoint_ffn)
        if checkpoint_ffn:
            # The FFN branch can be checkpointed independently from attention,
            # which makes the policy easy to study block by block.
            mlp_out = checkpoint(
                self._ffn_residual,
                ffn_input,
                use_reentrant=False,
                context_fn=self._checkpoint_context_fn("ffn", ffn_shape),
            )
        else:
            self.monitor.record_eager_forward(self.layer_idx, "ffn", ffn_shape)
            mlp_out = self._ffn_residual(ffn_input)
        x = x + mlp_out
        return x


class GPT2LMHeadModel(GPT2TransformerBase):
    def __init__(self, config: GPT2CheckpointConfig):
        self.recompute_monitor = ActivationRecomputeMonitor(
            enabled=config.monitor_recompute,
            verbose=config.trace_recompute,
        )
        super().__init__(
            config,
            block_factory=lambda layer_idx: Block(
                config,
                layer_idx=layer_idx,
                monitor=self.recompute_monitor,
            ),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.validate_input_window(input_ids)
        x = self.embed_inputs(input_ids)

        for block in self.blocks:
            x = block(x)

        logits, loss = self.finalize_logits(x, targets=targets)
        return logits, loss

    def reset_recompute_monitor(self) -> None:
        self.recompute_monitor.reset()

    def format_recompute_report(self) -> str:
        return self.recompute_monitor.format_report()

    def recompute_monitor_rows(self) -> list[dict[str, int | bool | str]]:
        return self.recompute_monitor.summary_rows()
