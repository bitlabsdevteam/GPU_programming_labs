from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from online_softmax_lab.config import GPT2Config
from online_softmax_lab.model import Block, GPT2LMHeadModel, MLP
from online_softmax_lab.online_softmax import stable_softmax


@dataclass
class AttentionShard:
    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor | None
    c_proj_weight: torch.Tensor


@dataclass
class MLPShard:
    c_fc_weight: torch.Tensor
    c_fc_bias: torch.Tensor | None
    c_proj_weight: torch.Tensor


@dataclass
class MemoryEvent:
    source: str
    destination: str
    label: str
    shape: tuple[int, ...]
    bytes_moved: int


@dataclass
class RunArtifacts:
    output_dir: Path
    metrics: dict[str, float | int | str | list[int] | dict[str, int]]


class MemoryTrace:
    """
    Educational memory-flow tracer.

    We treat the original model weights and persistent KV cache as HBM-resident.
    Every matmul or layer norm stages the tensors it needs from HBM into SRAM.
    Intermediate outputs can then be written back to HBM when they must survive
    beyond the current compute step.
    """

    def __init__(self, name: str):
        self.name = name
        self.events: list[MemoryEvent] = []

    def _record(self, source: str, destination: str, label: str, tensor: torch.Tensor) -> None:
        self.record_transfer(source, destination, label, tuple(tensor.shape), tensor.numel() * tensor.element_size())

    def record_transfer(
        self,
        source: str,
        destination: str,
        label: str,
        shape: tuple[int, ...],
        bytes_moved: int,
    ) -> None:
        self.events.append(
            MemoryEvent(
                source=source,
                destination=destination,
                label=label,
                shape=shape,
                bytes_moved=bytes_moved,
            )
        )

    def materialize_from_disk(self, tensor: torch.Tensor, label: str) -> None:
        self._record("DISK", "CPU", label, tensor)

    def place_in_hbm(self, tensor: torch.Tensor, label: str) -> None:
        self._record("CPU", "HBM", label, tensor)

    def load_from_hbm(self, tensor: torch.Tensor, label: str) -> torch.Tensor:
        self._record("HBM", "SRAM", label, tensor)
        return tensor.clone()

    def store_to_hbm(self, tensor: torch.Tensor, label: str) -> torch.Tensor:
        self._record("SRAM", "HBM", label, tensor)
        return tensor.clone()

    def print_summary(self, max_events: int) -> None:
        print(f"{self.name} trace summary:")
        totals = self.transfer_totals()
        print(f"  DISK -> CPU bytes = {totals['disk_to_cpu_bytes']}")
        print(f"  CPU -> HBM bytes  = {totals['cpu_to_hbm_bytes']}")
        print(f"  HBM -> SRAM bytes = {totals['hbm_to_sram_bytes']}")
        print(f"  SRAM -> HBM bytes = {totals['sram_to_hbm_bytes']}")
        print(f"  transfers         = {len(self.events)}")
        print(f"  showing first {min(max_events, len(self.events))} events:")
        for event in self.events[:max_events]:
            print(
                f"    {event.source:>4} -> {event.destination:<4} "
                f"{event.label:<48} shape={event.shape} bytes={event.bytes_moved}"
            )

    def transfer_totals(self) -> dict[str, int]:
        return {
            "disk_to_cpu_bytes": sum(event.bytes_moved for event in self.events if event.source == "DISK"),
            "cpu_to_hbm_bytes": sum(event.bytes_moved for event in self.events if event.source == "CPU"),
            "hbm_to_sram_bytes": sum(event.bytes_moved for event in self.events if event.source == "HBM"),
            "sram_to_hbm_bytes": sum(
                event.bytes_moved
                for event in self.events
                if event.destination == "HBM" and event.source == "SRAM"
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "transfer_totals": self.transfer_totals(),
            "events": [
                {
                    "source": event.source,
                    "destination": event.destination,
                    "label": event.label,
                    "shape": list(event.shape),
                    "bytes_moved": event.bytes_moved,
                }
                for event in self.events
            ],
        }


def stats_from_scores(scores: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    finite_mask = torch.isfinite(scores)
    row_has_any = finite_mask.any(dim=-1)

    raw_m = scores.max(dim=-1).values
    safe_m = torch.where(row_has_any, raw_m, torch.zeros_like(raw_m))
    shifted = scores - safe_m.unsqueeze(-1)
    exp_scores = torch.where(finite_mask, torch.exp(shifted), torch.zeros_like(scores))

    l = exp_scores.sum(dim=-1)
    o = torch.matmul(exp_scores, v)
    m = torch.where(row_has_any, raw_m, torch.full_like(raw_m, float("-inf")))
    return m, l, o


def split_into_heads(x: torch.Tensor, n_head: int, head_dim: int) -> torch.Tensor:
    batch_size, seq_len, _ = x.shape
    return x.view(batch_size, seq_len, n_head, head_dim).transpose(1, 2)


def merge_from_heads(x: torch.Tensor) -> torch.Tensor:
    batch_size, n_head, seq_len, head_dim = x.shape
    return x.transpose(1, 2).contiguous().view(batch_size, seq_len, n_head * head_dim)


def build_attention_shards(block: Block, tp_size: int) -> list[AttentionShard]:
    attn = block.attn
    if attn.n_head % tp_size != 0:
        raise ValueError("n_head must be divisible by tp_size")

    full_width = attn.n_head * attn.head_dim
    local_heads = attn.n_head // tp_size
    local_width = local_heads * attn.head_dim

    q_weight, k_weight, v_weight = attn.c_attn.weight.split(full_width, dim=0)
    if attn.c_attn.bias is not None:
        q_bias, k_bias, v_bias = attn.c_attn.bias.split(full_width, dim=0)
    else:
        q_bias = k_bias = v_bias = None

    c_proj_weight_shards = attn.c_proj.weight.split(local_width, dim=1)

    shards: list[AttentionShard] = []
    for rank in range(tp_size):
        start = rank * local_width
        end = start + local_width

        if q_bias is None or k_bias is None or v_bias is None:
            local_bias = None
        else:
            local_bias = torch.cat([q_bias[start:end], k_bias[start:end], v_bias[start:end]], dim=0)

        shards.append(
            AttentionShard(
                qkv_weight=torch.cat([q_weight[start:end], k_weight[start:end], v_weight[start:end]], dim=0),
                qkv_bias=local_bias,
                c_proj_weight=c_proj_weight_shards[rank],
            )
        )

    return shards


def build_mlp_shards(block: Block, tp_size: int) -> list[MLPShard]:
    mlp = block.mlp
    full_hidden = mlp.c_fc.weight.size(0)
    if full_hidden % tp_size != 0:
        raise ValueError("4 * n_embd must be divisible by tp_size")

    local_hidden = full_hidden // tp_size
    c_fc_weight_shards = mlp.c_fc.weight.split(local_hidden, dim=0)
    c_proj_weight_shards = mlp.c_proj.weight.split(local_hidden, dim=1)

    if mlp.c_fc.bias is not None:
        c_fc_bias_shards = mlp.c_fc.bias.split(local_hidden, dim=0)
    else:
        c_fc_bias_shards = [None] * tp_size

    shards: list[MLPShard] = []
    for rank in range(tp_size):
        shards.append(
            MLPShard(
                c_fc_weight=c_fc_weight_shards[rank],
                c_fc_bias=c_fc_bias_shards[rank],
                c_proj_weight=c_proj_weight_shards[rank],
            )
        )

    return shards


def merge_cache_shards(cache_by_rank: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    all_keys = torch.cat([keys for keys, _ in cache_by_rank], dim=1)
    all_values = torch.cat([values for _, values in cache_by_rank], dim=1)
    return all_keys, all_values


def layer_norm_hbm_to_hbm(x_hbm: torch.Tensor, layer_norm: nn.LayerNorm, trace: MemoryTrace, label: str) -> torch.Tensor:
    x_sram = trace.load_from_hbm(x_hbm, f"{label}.x")
    weight_sram = trace.load_from_hbm(layer_norm.weight, f"{label}.weight")
    if layer_norm.bias is not None:
        bias_sram = trace.load_from_hbm(layer_norm.bias, f"{label}.bias")
    else:
        bias_sram = None
    y_sram = F.layer_norm(x_sram, layer_norm.normalized_shape, weight_sram, bias_sram, layer_norm.eps)
    return trace.store_to_hbm(y_sram, f"{label}.out")


def residual_add_hbm_to_hbm(x_hbm: torch.Tensor, residual_hbm: torch.Tensor, trace: MemoryTrace, label: str) -> torch.Tensor:
    x_sram = trace.load_from_hbm(x_hbm, f"{label}.lhs")
    residual_sram = trace.load_from_hbm(residual_hbm, f"{label}.rhs")
    y_sram = x_sram + residual_sram
    return trace.store_to_hbm(y_sram, f"{label}.out")


def embed_tokens_hbm_to_hbm(model: GPT2LMHeadModel, input_ids: torch.Tensor, positions: torch.Tensor, trace: MemoryTrace, label: str) -> torch.Tensor:
    batch_size, seq_len = input_ids.shape
    token_rows = model.wte.weight.index_select(0, input_ids.reshape(-1)).view(batch_size, seq_len, -1)
    pos_rows = model.wpe.weight.index_select(0, positions.reshape(-1)).view(1, seq_len, -1).expand(batch_size, -1, -1)

    token_sram = trace.load_from_hbm(token_rows, f"{label}.wte_rows")
    pos_sram = trace.load_from_hbm(pos_rows, f"{label}.wpe_rows")
    x_sram = model.drop(token_sram + pos_sram)
    return trace.store_to_hbm(x_sram, f"{label}.out")


def run_local_attention_from_hbm(
    q_sram: torch.Tensor,
    k_hbm: torch.Tensor,
    v_hbm: torch.Tensor,
    *,
    attention_backend: str,
    block_size: int,
    query_positions: torch.Tensor,
    trace: MemoryTrace,
    label: str,
) -> torch.Tensor:
    if attention_backend == "online":
        batch_size, n_head, t_q, head_dim = q_sram.shape
        m = torch.full((batch_size, n_head, t_q), float("-inf"), dtype=q_sram.dtype, device=q_sram.device)
        l = torch.zeros((batch_size, n_head, t_q), dtype=q_sram.dtype, device=q_sram.device)
        o = torch.zeros((batch_size, n_head, t_q, head_dim), dtype=q_sram.dtype, device=q_sram.device)

        scale = 1.0 / math.sqrt(head_dim)
        t_k = k_hbm.size(-2)
        for block_start in range(0, t_k, block_size):
            block_end = min(block_start + block_size, t_k)
            k_block = trace.load_from_hbm(k_hbm[:, :, block_start:block_end, :], f"{label}.k_block[{block_start}:{block_end}]")
            v_block = trace.load_from_hbm(v_hbm[:, :, block_start:block_end, :], f"{label}.v_block[{block_start}:{block_end}]")

            scores_block = torch.matmul(q_sram, k_block.transpose(-2, -1)) * scale
            key_positions = torch.arange(block_start, block_end, device=q_sram.device)
            illegal = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
            scores_block = scores_block.masked_fill(
                illegal.view(1, 1, t_q, block_end - block_start),
                float("-inf"),
            )

            block_m, block_l, block_o = stats_from_scores(scores_block, v_block)
            new_m = torch.maximum(m, block_m)
            old_scale = torch.exp(m - new_m)
            block_scale = torch.exp(block_m - new_m)
            l = old_scale * l + block_scale * block_l
            o = old_scale.unsqueeze(-1) * o + block_scale.unsqueeze(-1) * block_o
            m = new_m

        return o / l.unsqueeze(-1)

    k_sram = trace.load_from_hbm(k_hbm, f"{label}.k_full")
    v_sram = trace.load_from_hbm(v_hbm, f"{label}.v_full")
    scores = torch.matmul(q_sram, k_sram.transpose(-2, -1)) / math.sqrt(q_sram.size(-1))
    key_positions = torch.arange(k_sram.size(-2), device=q_sram.device)
    illegal = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
    scores = scores.masked_fill(illegal.view(1, 1, q_sram.size(-2), k_sram.size(-2)), float("-inf"))
    weights = stable_softmax(scores, dim=-1)
    return torch.matmul(weights, v_sram)


def tensor_parallel_attention_hbm(
    block: Block,
    x_hbm: torch.Tensor,
    *,
    attention_backend: str,
    tp_size: int,
    past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None,
    trace: MemoryTrace,
    layer_idx: int,
    phase: str,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    attn = block.attn
    attention_shards = build_attention_shards(block, tp_size=tp_size)
    local_heads = attn.n_head // tp_size
    local_width = local_heads * attn.head_dim

    past_len = 0 if past_kv is None else past_kv[0][0].size(-2)
    query_positions = past_len + torch.arange(x_hbm.size(1), device=x_hbm.device)

    partial_outputs = []
    new_cache: list[tuple[torch.Tensor, torch.Tensor]] = []

    for rank, shard in enumerate(attention_shards):
        prefix = f"{phase}.layer{layer_idx}.rank{rank}.attn"
        x_sram = trace.load_from_hbm(x_hbm, f"{prefix}.x")
        qkv_weight_sram = trace.load_from_hbm(shard.qkv_weight, f"{prefix}.qkv_weight")
        if shard.qkv_bias is not None:
            qkv_bias_sram = trace.load_from_hbm(shard.qkv_bias, f"{prefix}.qkv_bias")
        else:
            qkv_bias_sram = None

        local_qkv = F.linear(x_sram, qkv_weight_sram, qkv_bias_sram)
        local_q, local_k_new, local_v_new = local_qkv.split(local_width, dim=-1)

        local_q = split_into_heads(local_q, local_heads, attn.head_dim)
        local_k_new = split_into_heads(local_k_new, local_heads, attn.head_dim)
        local_v_new = split_into_heads(local_v_new, local_heads, attn.head_dim)

        local_k_new_hbm = trace.store_to_hbm(local_k_new, f"{prefix}.new_k_cache")
        local_v_new_hbm = trace.store_to_hbm(local_v_new, f"{prefix}.new_v_cache")

        if past_kv is None:
            local_k_hbm = local_k_new_hbm
            local_v_hbm = local_v_new_hbm
        else:
            past_k_sram = trace.load_from_hbm(past_kv[rank][0], f"{prefix}.past_k_cache_for_append")
            past_v_sram = trace.load_from_hbm(past_kv[rank][1], f"{prefix}.past_v_cache_for_append")
            local_k_hbm = trace.store_to_hbm(torch.cat([past_k_sram, local_k_new_hbm], dim=-2), f"{prefix}.updated_k_cache")
            local_v_hbm = trace.store_to_hbm(torch.cat([past_v_sram, local_v_new_hbm], dim=-2), f"{prefix}.updated_v_cache")

        new_cache.append((local_k_hbm, local_v_hbm))

        local_y = run_local_attention_from_hbm(
            local_q,
            local_k_hbm,
            local_v_hbm,
            attention_backend=attention_backend,
            block_size=attn.online_softmax_block_size,
            query_positions=query_positions,
            trace=trace,
            label=f"{prefix}.score_tiles",
        )
        local_y = merge_from_heads(local_y)

        c_proj_weight_sram = trace.load_from_hbm(shard.c_proj_weight, f"{prefix}.c_proj_weight")
        partial_outputs.append(F.linear(local_y, c_proj_weight_sram, bias=None))

    y_sram = sum(partial_outputs)
    if attn.c_proj.bias is not None:
        c_proj_bias_sram = trace.load_from_hbm(attn.c_proj.bias, f"{phase}.layer{layer_idx}.attn.c_proj_bias")
        y_sram = y_sram + c_proj_bias_sram
    y_sram = attn.resid_dropout(y_sram)
    y_hbm = trace.store_to_hbm(y_sram, f"{phase}.layer{layer_idx}.attn.out")
    return y_hbm, new_cache


def tensor_parallel_mlp_hbm(
    block: Block,
    x_hbm: torch.Tensor,
    *,
    tp_size: int,
    trace: MemoryTrace,
    layer_idx: int,
    phase: str,
) -> torch.Tensor:
    mlp: MLP = block.mlp
    mlp_shards = build_mlp_shards(block, tp_size=tp_size)

    partial_outputs = []
    for rank, shard in enumerate(mlp_shards):
        prefix = f"{phase}.layer{layer_idx}.rank{rank}.mlp"
        x_sram = trace.load_from_hbm(x_hbm, f"{prefix}.x")
        c_fc_weight_sram = trace.load_from_hbm(shard.c_fc_weight, f"{prefix}.c_fc_weight")
        if shard.c_fc_bias is not None:
            c_fc_bias_sram = trace.load_from_hbm(shard.c_fc_bias, f"{prefix}.c_fc_bias")
        else:
            c_fc_bias_sram = None

        local_hidden = F.linear(x_sram, c_fc_weight_sram, c_fc_bias_sram)
        if mlp.activation == "gelu":
            local_hidden = mlp.gelu(local_hidden)
        elif mlp.activation == "gelu_new":
            local_hidden = F.gelu(local_hidden, approximate="tanh")
        else:
            raise ValueError(f"unknown MLP activation: {mlp.activation}")

        c_proj_weight_sram = trace.load_from_hbm(shard.c_proj_weight, f"{prefix}.c_proj_weight")
        partial_outputs.append(F.linear(local_hidden, c_proj_weight_sram, bias=None))

    y_sram = sum(partial_outputs)
    if mlp.c_proj.bias is not None:
        c_proj_bias_sram = trace.load_from_hbm(mlp.c_proj.bias, f"{phase}.layer{layer_idx}.mlp.c_proj_bias")
        y_sram = y_sram + c_proj_bias_sram
    y_sram = mlp.dropout(y_sram)
    return trace.store_to_hbm(y_sram, f"{phase}.layer{layer_idx}.mlp.out")


def tensor_parallel_model_forward_hbm(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,
    *,
    attention_backend: str,
    tp_size: int,
    past_kv: list[list[tuple[torch.Tensor, torch.Tensor]]] | None,
    use_cache: bool,
    trace: MemoryTrace,
    phase: str,
) -> tuple[torch.Tensor, list[list[tuple[torch.Tensor, torch.Tensor]]] | None]:
    _, seq_len = input_ids.shape
    if past_kv is None:
        past_len = 0
    else:
        past_len = past_kv[0][0][0].size(-2)

    if past_len + seq_len > model.config.block_size:
        raise ValueError("past sequence length plus current sequence length exceeds model block_size")

    positions = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0)
    x_hbm = embed_tokens_hbm_to_hbm(model, input_ids, positions, trace, f"{phase}.embed")

    new_past: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    for layer_idx, block in enumerate(model.blocks):
        layer_past = None if past_kv is None else past_kv[layer_idx]

        x_ln1_hbm = layer_norm_hbm_to_hbm(x_hbm, block.ln_1, trace, f"{phase}.layer{layer_idx}.ln_1")
        attn_out_hbm, layer_cache = tensor_parallel_attention_hbm(
            block,
            x_ln1_hbm,
            attention_backend=attention_backend,
            tp_size=tp_size,
            past_kv=layer_past,
            trace=trace,
            layer_idx=layer_idx,
            phase=phase,
        )
        x_hbm = residual_add_hbm_to_hbm(x_hbm, attn_out_hbm, trace, f"{phase}.layer{layer_idx}.attn_residual")

        x_ln2_hbm = layer_norm_hbm_to_hbm(x_hbm, block.ln_2, trace, f"{phase}.layer{layer_idx}.ln_2")
        mlp_out_hbm = tensor_parallel_mlp_hbm(
            block,
            x_ln2_hbm,
            tp_size=tp_size,
            trace=trace,
            layer_idx=layer_idx,
            phase=phase,
        )
        x_hbm = residual_add_hbm_to_hbm(x_hbm, mlp_out_hbm, trace, f"{phase}.layer{layer_idx}.mlp_residual")

        if use_cache and layer_cache is not None:
            new_past.append(layer_cache)

    x_ln_f_hbm = layer_norm_hbm_to_hbm(x_hbm, model.ln_f, trace, f"{phase}.ln_f")
    x_ln_f_sram = trace.load_from_hbm(x_ln_f_hbm, f"{phase}.lm_head.x")
    lm_head_weight_sram = trace.load_from_hbm(model.lm_head.weight, f"{phase}.lm_head.weight")
    logits = F.linear(x_ln_f_sram, lm_head_weight_sram, model.lm_head.bias)
    return logits, (new_past if use_cache else None)


def place_model_weights_in_hbm(model: GPT2LMHeadModel, tp_size: int, trace: MemoryTrace) -> None:
    trace.place_in_hbm(model.wte.weight, "model.wte.weight")
    trace.place_in_hbm(model.wpe.weight, "model.wpe.weight")

    for layer_idx, block in enumerate(model.blocks):
        trace.place_in_hbm(block.ln_1.weight, f"layer{layer_idx}.ln_1.weight")
        if block.ln_1.bias is not None:
            trace.place_in_hbm(block.ln_1.bias, f"layer{layer_idx}.ln_1.bias")

        for rank, shard in enumerate(build_attention_shards(block, tp_size=tp_size)):
            trace.place_in_hbm(shard.qkv_weight, f"layer{layer_idx}.rank{rank}.attn.qkv_weight")
            if shard.qkv_bias is not None:
                trace.place_in_hbm(shard.qkv_bias, f"layer{layer_idx}.rank{rank}.attn.qkv_bias")
            trace.place_in_hbm(shard.c_proj_weight, f"layer{layer_idx}.rank{rank}.attn.c_proj_weight")

        if block.attn.c_proj.bias is not None:
            trace.place_in_hbm(block.attn.c_proj.bias, f"layer{layer_idx}.attn.c_proj_bias")

        trace.place_in_hbm(block.ln_2.weight, f"layer{layer_idx}.ln_2.weight")
        if block.ln_2.bias is not None:
            trace.place_in_hbm(block.ln_2.bias, f"layer{layer_idx}.ln_2.bias")

        for rank, shard in enumerate(build_mlp_shards(block, tp_size=tp_size)):
            trace.place_in_hbm(shard.c_fc_weight, f"layer{layer_idx}.rank{rank}.mlp.c_fc_weight")
            if shard.c_fc_bias is not None:
                trace.place_in_hbm(shard.c_fc_bias, f"layer{layer_idx}.rank{rank}.mlp.c_fc_bias")
            trace.place_in_hbm(shard.c_proj_weight, f"layer{layer_idx}.rank{rank}.mlp.c_proj_weight")

        if block.mlp.c_proj.bias is not None:
            trace.place_in_hbm(block.mlp.c_proj.bias, f"layer{layer_idx}.mlp.c_proj_bias")

    trace.place_in_hbm(model.ln_f.weight, "model.ln_f.weight")
    if model.ln_f.bias is not None:
        trace.place_in_hbm(model.ln_f.bias, "model.ln_f.bias")


def dtype_from_name(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unknown dtype: {name}")


def sanitize_model_id(model_id: str) -> str:
    return model_id.replace("/", "--")


def resolve_output_dir(output_dir: str | None, model_id: str, attention_backend: str) -> Path:
    if output_dir is not None:
        return Path(output_dir)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return PROJECT_ROOT / "outputs" / "hf_tensor_parallel" / f"{sanitize_model_id(model_id)}_{attention_backend}_{timestamp}"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def download_hugging_face_snapshot(
    model_id: str,
    *,
    revision: str | None,
    cache_dir: str | None,
    local_files_only: bool,
) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face loading requires `transformers` and `huggingface_hub`. "
            "Install them with `pip install -r requirements.txt`."
        ) from exc

    snapshot_path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        allow_patterns=[
            "*.bin",
            "*.json",
            "*.model",
            "*.safetensors",
            "*.txt",
        ],
    )
    return Path(snapshot_path)


def load_hugging_face_gpt2(
    model_id: str,
    *,
    revision: str | None,
    cache_dir: str | None,
    local_files_only: bool,
) -> tuple[Any, Any, Path]:
    try:
        from transformers import AutoTokenizer
        from transformers import GPT2LMHeadModel as HFGPT2LMHeadModel
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face loading requires `transformers` and `huggingface_hub`. "
            "Install them with `pip install -r requirements.txt`."
        ) from exc

    snapshot_path = download_hugging_face_snapshot(
        model_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
    hf_model = HFGPT2LMHeadModel.from_pretrained(snapshot_path, local_files_only=True)
    hf_model.eval()
    return tokenizer, hf_model, snapshot_path


def trace_hf_checkpoint_materialization(hf_model: Any, trace: MemoryTrace) -> None:
    for name, param in hf_model.named_parameters():
        trace.materialize_from_disk(param.detach(), f"hf_checkpoint.{name}")


def build_local_config_from_hf(hf_config: Any, attention_backend: str, online_softmax_block_size: int) -> GPT2Config:
    return GPT2Config(
        vocab_size=hf_config.vocab_size,
        block_size=hf_config.n_positions,
        n_layer=hf_config.n_layer,
        n_head=hf_config.n_head,
        n_embd=hf_config.n_embd,
        dropout=0.0,
        bias=True,
        attention_backend=attention_backend,
        online_softmax_block_size=online_softmax_block_size,
        mlp_activation="gelu_new",
    )


@torch.no_grad()
def convert_hf_gpt2_to_local(
    hf_model: Any,
    *,
    attention_backend: str,
    online_softmax_block_size: int,
) -> GPT2LMHeadModel:
    """
    Copy Hugging Face GPT-2 weights into the local educational model.

    Hugging Face GPT-2 uses Conv1D modules whose stored weights have shape
    [in_features, out_features]. Local PyTorch Linear layers store the same
    matrices as [out_features, in_features], so every Conv1D weight is
    transposed during the copy.
    """

    config = build_local_config_from_hf(
        hf_model.config,
        attention_backend=attention_backend,
        online_softmax_block_size=online_softmax_block_size,
    )
    local_model = GPT2LMHeadModel(config)

    local_model.wte.weight.copy_(hf_model.transformer.wte.weight)
    local_model.wpe.weight.copy_(hf_model.transformer.wpe.weight)

    for layer_idx, (local_block, hf_block) in enumerate(zip(local_model.blocks, hf_model.transformer.h)):
        local_block.ln_1.weight.copy_(hf_block.ln_1.weight)
        local_block.ln_1.bias.copy_(hf_block.ln_1.bias)
        local_block.ln_2.weight.copy_(hf_block.ln_2.weight)
        local_block.ln_2.bias.copy_(hf_block.ln_2.bias)

        local_block.attn.c_attn.weight.copy_(hf_block.attn.c_attn.weight.t())
        local_block.attn.c_attn.bias.copy_(hf_block.attn.c_attn.bias)
        local_block.attn.c_proj.weight.copy_(hf_block.attn.c_proj.weight.t())
        local_block.attn.c_proj.bias.copy_(hf_block.attn.c_proj.bias)

        local_block.mlp.c_fc.weight.copy_(hf_block.mlp.c_fc.weight.t())
        local_block.mlp.c_fc.bias.copy_(hf_block.mlp.c_fc.bias)
        local_block.mlp.c_proj.weight.copy_(hf_block.mlp.c_proj.weight.t())
        local_block.mlp.c_proj.bias.copy_(hf_block.mlp.c_proj.bias)

        if local_block.attn.n_head != hf_model.config.n_head:
            raise RuntimeError(f"layer {layer_idx} head count changed during conversion")

    local_model.ln_f.weight.copy_(hf_model.transformer.ln_f.weight)
    local_model.ln_f.bias.copy_(hf_model.transformer.ln_f.bias)
    local_model.lm_head.weight = local_model.wte.weight
    local_model.eval()
    return local_model


def normalize_hf_cache(past_key_values: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(past_key_values, "to_legacy_cache"):
        past_key_values = past_key_values.to_legacy_cache()
    return [(layer[0], layer[1]) for layer in past_key_values]


def print_full_cache_differences(
    label: str,
    lhs_name: str,
    lhs_cache: list[tuple[torch.Tensor, torch.Tensor]],
    rhs_name: str,
    rhs_cache: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    for layer_idx, (lhs_layer_cache, rhs_layer_cache) in enumerate(zip(lhs_cache, rhs_cache)):
        lhs_k, lhs_v = lhs_layer_cache
        rhs_k, rhs_v = rhs_layer_cache
        print(f"layer {layer_idx} max |{label} K {lhs_name} - {rhs_name}| =", (lhs_k - rhs_k).abs().max().item())
        print(f"layer {layer_idx} max |{label} V {lhs_name} - {rhs_name}| =", (lhs_v - rhs_v).abs().max().item())


def print_cache_differences(
    label: str,
    full_cache: list[tuple[torch.Tensor, torch.Tensor]],
    tp_cache: list[list[tuple[torch.Tensor, torch.Tensor]]],
) -> None:
    for layer_idx, (full_layer_cache, tp_layer_cache) in enumerate(zip(full_cache, tp_cache)):
        full_k, full_v = full_layer_cache
        tp_k, tp_v = merge_cache_shards(tp_layer_cache)
        print(f"layer {layer_idx} max |{label} K - tp| =", (full_k - tp_k).abs().max().item())
        print(f"layer {layer_idx} max |{label} V - tp| =", (full_v - tp_v).abs().max().item())


def max_cache_difference(
    lhs_cache: list[tuple[torch.Tensor, torch.Tensor]],
    rhs_cache: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[float, float]:
    max_k = 0.0
    max_v = 0.0
    for (lhs_k, lhs_v), (rhs_k, rhs_v) in zip(lhs_cache, rhs_cache):
        max_k = max(max_k, float((lhs_k - rhs_k).abs().max().item()))
        max_v = max(max_v, float((lhs_v - rhs_v).abs().max().item()))
    return max_k, max_v


def max_cache_difference_vs_tp(
    full_cache: list[tuple[torch.Tensor, torch.Tensor]],
    tp_cache: list[list[tuple[torch.Tensor, torch.Tensor]]],
) -> tuple[float, float]:
    merged_tp = [merge_cache_shards(layer_cache) for layer_cache in tp_cache]
    return max_cache_difference(full_cache, merged_tp)


def describe_process(model: GPT2LMHeadModel, tp_size: int, attention_backend: str) -> None:
    print(f"virtual tensor-parallel ranks = {tp_size}")
    print(f"attention backend            = {attention_backend}")
    print(f"number of GPT-2 blocks       = {len(model.blocks)}")
    print("memory process:")
    print("1. Hugging Face cached checkpoint tensors are materialized from DISK into CPU memory")
    print("2. converted local GPT-2 weights are copied CPU -> HBM before inference starts")
    print("3. prompt prefill loads touched embedding rows and layer weights from HBM into SRAM")
    print("4. each layer writes newly produced K/V into HBM as the persistent KV cache")
    print("5. attention loads K/V from HBM into SRAM: full history for naive, blocks for online")
    print("6. MHA `c_proj` partial outputs are summed across ranks")
    print("7. FFN `c_proj` partial outputs are summed across ranks")
    print("8. decode reuses the HBM KV cache, stages old K/V for append, and writes updated K/V back")


def next_token_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)


def save_run_artifacts(
    *,
    output_dir: Path,
    args: argparse.Namespace,
    metrics: dict[str, Any],
    startup_trace: MemoryTrace,
    prefill_trace: MemoryTrace,
    decode_trace: MemoryTrace,
    generated_text: str,
) -> RunArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "run_args.json", vars(args))
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "startup_trace.json", startup_trace.to_dict())
    write_json(output_dir / "prefill_trace.json", prefill_trace.to_dict())
    write_json(output_dir / "decode_trace.json", decode_trace.to_dict())
    write_text(output_dir / "generated_text.txt", generated_text)
    return RunArtifacts(output_dir=output_dir, metrics=metrics)


@torch.no_grad()
def verify_hf_tensor_parallel(
    *,
    args: argparse.Namespace,
    hf_model_id: str,
    prompt: str,
    attention_backend: str,
    device: str,
    dtype_name: str,
    max_new_tokens: int,
    max_trace_events: int,
    online_softmax_block_size: int,
    hf_revision: str | None,
    hf_cache_dir: str | None,
    local_files_only: bool,
    tp_size: int,
    output_dir: str | None,
) -> RunArtifacts:
    if max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be at least 1 so prefill can produce a next token")

    dtype = dtype_from_name(dtype_name)
    startup_trace = MemoryTrace("startup")
    prefill_trace = MemoryTrace("prefill")
    decode_trace = MemoryTrace("decode")
    resolved_output_dir = resolve_output_dir(output_dir, hf_model_id, attention_backend)

    tokenizer, hf_model, snapshot_path = load_hugging_face_gpt2(
        hf_model_id,
        revision=hf_revision,
        cache_dir=hf_cache_dir,
        local_files_only=local_files_only,
    )
    trace_hf_checkpoint_materialization(hf_model, startup_trace)

    local_model = convert_hf_gpt2_to_local(
        hf_model,
        attention_backend=attention_backend,
        online_softmax_block_size=online_softmax_block_size,
    )

    hf_model.to(device=device, dtype=dtype)
    local_model.to(device=device, dtype=dtype)
    hf_model.eval()
    local_model.eval()

    place_model_weights_in_hbm(local_model, tp_size=tp_size, trace=startup_trace)

    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    if input_ids.numel() == 0:
        raise ValueError("prompt tokenized to an empty sequence")
    if input_ids.size(1) + max_new_tokens > local_model.config.block_size:
        raise ValueError("prompt plus requested generated tokens exceeds the GPT-2 context window")

    prefill_trace.record_transfer(
        "CPU",
        "HBM",
        "prefill.input_ids",
        tuple(input_ids.shape),
        input_ids.numel() * input_ids.element_size(),
    )

    hf_prompt_out = hf_model(input_ids, use_cache=True, return_dict=True)
    hf_prompt_cache = normalize_hf_cache(hf_prompt_out.past_key_values)
    local_naive_prompt_logits, _, local_naive_prompt_cache = local_model(
        input_ids,
        use_cache=True,
        attention_backend="naive",
    )
    if local_naive_prompt_cache is None:
        raise RuntimeError("expected local naive prefill to return KV cache")

    naive_next_input = next_token_from_logits(local_naive_prompt_logits)
    hf_decode_out = hf_model(
        naive_next_input,
        past_key_values=hf_prompt_out.past_key_values,
        use_cache=True,
        return_dict=True,
    )
    hf_decode_cache = normalize_hf_cache(hf_decode_out.past_key_values)
    local_naive_decode_logits, _, local_naive_decode_cache = local_model(
        naive_next_input,
        past_kv=local_naive_prompt_cache,
        use_cache=True,
        attention_backend="naive",
    )
    if local_naive_decode_cache is None:
        raise RuntimeError("expected local naive decode to return KV cache")

    local_online_prompt_logits, _, local_online_prompt_cache = local_model(
        input_ids,
        use_cache=True,
        attention_backend="online",
    )
    if local_online_prompt_cache is None:
        raise RuntimeError("expected local online prefill to return KV cache")
    local_online_decode_logits, _, local_online_decode_cache = local_model(
        naive_next_input,
        past_kv=local_online_prompt_cache,
        use_cache=True,
        attention_backend="online",
    )
    if local_online_decode_cache is None:
        raise RuntimeError("expected local online decode to return KV cache")

    full_prompt_logits, _, full_prompt_cache = local_model(
        input_ids,
        use_cache=True,
        attention_backend=attention_backend,
    )
    tp_prompt_logits, tp_prompt_cache = tensor_parallel_model_forward_hbm(
        local_model,
        input_ids,
        attention_backend=attention_backend,
        tp_size=tp_size,
        past_kv=None,
        use_cache=True,
        trace=prefill_trace,
        phase="prefill",
    )
    if full_prompt_cache is None or tp_prompt_cache is None:
        raise RuntimeError("expected prompt prefill to return KV caches")

    generated_ids = torch.cat([input_ids, next_token_from_logits(full_prompt_logits)], dim=1)
    next_input = generated_ids[:, -1:]
    full_decode_cache = full_prompt_cache
    tp_decode_cache = tp_prompt_cache
    full_decode_logits = tp_decode_logits = None

    for step in range(1, max_new_tokens):
        decode_trace.record_transfer(
            "CPU",
            "HBM",
            f"decode.step{step}.input_ids",
            tuple(next_input.shape),
            next_input.numel() * next_input.element_size(),
        )
        full_decode_logits, _, full_decode_cache = local_model(
            next_input,
            past_kv=full_decode_cache,
            use_cache=True,
            attention_backend=attention_backend,
        )
        tp_decode_logits, tp_decode_cache = tensor_parallel_model_forward_hbm(
            local_model,
            next_input,
            attention_backend=attention_backend,
            tp_size=tp_size,
            past_kv=tp_decode_cache,
            use_cache=True,
            trace=decode_trace,
            phase=f"decode.step{step}",
        )
        if full_decode_cache is None or tp_decode_cache is None:
            raise RuntimeError("expected decode to return KV caches")
        next_input = next_token_from_logits(tp_decode_logits)
        generated_ids = torch.cat([generated_ids, next_input], dim=1)

    hf_prompt_k_diff, hf_prompt_v_diff = max_cache_difference(hf_prompt_cache, local_naive_prompt_cache)
    hf_decode_k_diff, hf_decode_v_diff = max_cache_difference(hf_decode_cache, local_naive_decode_cache)
    tp_prompt_k_diff, tp_prompt_v_diff = max_cache_difference_vs_tp(full_prompt_cache, tp_prompt_cache)
    tp_decode_k_diff, tp_decode_v_diff = max_cache_difference_vs_tp(full_decode_cache, tp_decode_cache)
    generated_text = tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=True)
    metrics = {
        "hf_model_id": hf_model_id,
        "hf_revision": hf_revision or "main",
        "snapshot_path": str(snapshot_path),
        "attention_backend": attention_backend,
        "dtype": dtype_name,
        "device": device,
        "tp_size": tp_size,
        "prompt_tokens": int(input_ids.size(1)),
        "generated_tokens": int(generated_ids.size(1) - input_ids.size(1)),
        "full_cache_shape_layer0": list(full_decode_cache[0][0].shape),
        "rank0_cache_shape_layer0": list(tp_decode_cache[0][0][0].shape),
        "rank1_cache_shape_layer0": list(tp_decode_cache[0][1][0].shape),
        "hf_prompt_logits_vs_local_naive_max_abs": float((hf_prompt_out.logits - local_naive_prompt_logits).abs().max().item()),
        "hf_decode_logits_vs_local_naive_max_abs": float((hf_decode_out.logits - local_naive_decode_logits).abs().max().item()),
        "local_naive_prompt_vs_local_online_prompt_max_abs": float((local_naive_prompt_logits - local_online_prompt_logits).abs().max().item()),
        "local_naive_decode_vs_local_online_decode_max_abs": float((local_naive_decode_logits - local_online_decode_logits).abs().max().item()),
        "full_prompt_logits_vs_tensor_parallel_max_abs": float((full_prompt_logits - tp_prompt_logits).abs().max().item()),
        "full_decode_logits_vs_tensor_parallel_max_abs": float(0.0 if full_decode_logits is None or tp_decode_logits is None else (full_decode_logits - tp_decode_logits).abs().max().item()),
        "hf_prompt_cache_k_vs_local_naive_max_abs": hf_prompt_k_diff,
        "hf_prompt_cache_v_vs_local_naive_max_abs": hf_prompt_v_diff,
        "hf_decode_cache_k_vs_local_naive_max_abs": hf_decode_k_diff,
        "hf_decode_cache_v_vs_local_naive_max_abs": hf_decode_v_diff,
        "tp_prompt_cache_k_vs_full_max_abs": tp_prompt_k_diff,
        "tp_prompt_cache_v_vs_full_max_abs": tp_prompt_v_diff,
        "tp_decode_cache_k_vs_full_max_abs": tp_decode_k_diff,
        "tp_decode_cache_v_vs_full_max_abs": tp_decode_v_diff,
        "startup_trace_totals": startup_trace.transfer_totals(),
        "prefill_trace_totals": prefill_trace.transfer_totals(),
        "decode_trace_totals": decode_trace.transfer_totals(),
    }
    artifacts = save_run_artifacts(
        output_dir=resolved_output_dir,
        args=args,
        metrics=metrics,
        startup_trace=startup_trace,
        prefill_trace=prefill_trace,
        decode_trace=decode_trace,
        generated_text=generated_text,
    )

    describe_process(local_model, tp_size=tp_size, attention_backend=attention_backend)
    print(f"hf model id                  = {hf_model_id}")
    print(f"hf snapshot path             = {snapshot_path}")
    print(f"prompt tokens                = {input_ids.size(1)}")
    print(f"generated tokens             = {generated_ids.size(1) - input_ids.size(1)}")
    print(f"artifacts                    = {artifacts.output_dir}")
    print("generated text:")
    print(generated_text)
    print()
    print("validation:")
    print("max |HF prompt logits - local naive| =", metrics["hf_prompt_logits_vs_local_naive_max_abs"])
    print("max |HF decode logits - local naive| =", metrics["hf_decode_logits_vs_local_naive_max_abs"])
    print("max |local naive prompt logits - local online| =", metrics["local_naive_prompt_vs_local_online_prompt_max_abs"])
    print("max |local naive decode logits - local online| =", metrics["local_naive_decode_vs_local_online_decode_max_abs"])
    print("max |full prompt logits - tensor parallel| =", metrics["full_prompt_logits_vs_tensor_parallel_max_abs"])
    if full_decode_logits is not None and tp_decode_logits is not None:
        print("max |full decode logits - tensor parallel| =", metrics["full_decode_logits_vs_tensor_parallel_max_abs"])
    print_full_cache_differences("prompt", "HF", hf_prompt_cache, "local naive", local_naive_prompt_cache)
    print_full_cache_differences("decode", "HF", hf_decode_cache, "local naive", local_naive_decode_cache)
    print_cache_differences("prompt", full_prompt_cache, tp_prompt_cache)
    print_cache_differences("decode", full_decode_cache, tp_decode_cache)
    print("layer 0 full cache shape      =", tuple(full_decode_cache[0][0].shape))
    print("layer 0 rank 0 cache shape    =", tuple(tp_decode_cache[0][0][0].shape))
    print("layer 0 rank 1 cache shape    =", tuple(tp_decode_cache[0][1][0].shape))

    startup_trace.print_summary(max_events=max_trace_events)
    prefill_trace.print_summary(max_events=max_trace_events)
    decode_trace.print_summary(max_events=max_trace_events)

    print("If these differences are near zero, the Hugging Face GPT-2 + HBM/SRAM simulation is exact.")
    return artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Virtual 2-GPU tensor-parallel Hugging Face GPT-2 inference with HBM/SRAM staging.")
    parser.add_argument("--hf-model-id", default="gpt2")
    parser.add_argument("--hf-revision", default=None)
    parser.add_argument("--hf-cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prompt", default="online softmax lets attention")
    parser.add_argument("--attention-backend", choices=["naive", "online"], default="online")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=2)
    parser.add_argument("--max-trace-events", type=int, default=18)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--online-softmax-block-size", type=int, default=64)
    parser.add_argument("--output-dir", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    verify_hf_tensor_parallel(
        args=args,
        hf_model_id=args.hf_model_id,
        prompt=args.prompt,
        attention_backend=args.attention_backend,
        device=args.device,
        dtype_name=args.dtype,
        max_new_tokens=args.max_new_tokens,
        max_trace_events=args.max_trace_events,
        online_softmax_block_size=args.online_softmax_block_size,
        hf_revision=args.hf_revision,
        hf_cache_dir=args.hf_cache_dir,
        local_files_only=args.local_files_only,
        tp_size=2,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
