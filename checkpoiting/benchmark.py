from __future__ import annotations

import time
from statistics import mean

import torch

from .config import GPT2CheckpointConfig
from .model import GPT2LMHeadModel, VALID_RECOMPUTE_POLICIES


def estimate_attention_forward_flops(config: GPT2CheckpointConfig, batch_size: int, seq_len: int) -> int:
    channels = config.n_embd
    heads = config.n_head
    head_dim = channels // heads

    qkv_proj = 2 * batch_size * seq_len * channels * (3 * channels)
    attn_scores = 2 * batch_size * heads * seq_len * seq_len * head_dim
    softmax = 5 * batch_size * heads * seq_len * seq_len
    attn_weighted_sum = 2 * batch_size * heads * seq_len * seq_len * head_dim
    out_proj = 2 * batch_size * seq_len * channels * channels
    return qkv_proj + attn_scores + softmax + attn_weighted_sum + out_proj


def estimate_ffn_forward_flops(config: GPT2CheckpointConfig, batch_size: int, seq_len: int) -> int:
    channels = config.n_embd
    hidden = 4 * channels

    fc1 = 2 * batch_size * seq_len * channels * hidden
    gelu = 8 * batch_size * seq_len * hidden
    fc2 = 2 * batch_size * seq_len * hidden * channels
    return fc1 + gelu + fc2


def estimate_recompute_flops(config: GPT2CheckpointConfig, batch_size: int, seq_len: int, monitor_rows: list[dict]) -> tuple[int, dict[str, int]]:
    attn_flops = estimate_attention_forward_flops(config, batch_size, seq_len)
    ffn_flops = estimate_ffn_forward_flops(config, batch_size, seq_len)

    by_section = {"mha": 0, "ffn": 0}
    for row in monitor_rows:
        section = row["section"]
        recompute_calls = int(row["backward_recompute"])
        if section == "mha":
            by_section[section] += recompute_calls * attn_flops
        elif section == "ffn":
            by_section[section] += recompute_calls * ffn_flops

    return by_section["mha"] + by_section["ffn"], by_section


def run_single_policy(
    *,
    policy: str,
    batch_size: int = 4,
    seq_len: int = 128,
    vocab_size: int = 512,
    n_layer: int = 4,
    n_head: int = 4,
    n_embd: int = 128,
    dropout: float = 0.0,
    device: str | None = None,
    warmup_steps: int = 1,
    measure_steps: int = 3,
    seed: int = 1234,
) -> dict:
    if policy not in VALID_RECOMPUTE_POLICIES:
        raise ValueError(f"unknown recompute policy: {policy}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    config = GPT2CheckpointConfig(
        vocab_size=vocab_size,
        block_size=seq_len,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        activation_recompute=policy,
        monitor_recompute=True,
        trace_recompute=False,
    )

    model = GPT2LMHeadModel(config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    step_times_ms: list[float] = []
    peak_memory_mb: list[float] = []
    peak_reserved_mb: list[float] = []
    losses: list[float] = []
    final_monitor_rows: list[dict] = []

    for step_idx in range(warmup_steps + measure_steps):
        optimizer.zero_grad(set_to_none=True)
        model.reset_recompute_monitor()

        if device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device=device)
            torch.cuda.synchronize(device=device)

        start = time.perf_counter()
        _, loss = model(input_ids, targets=targets)
        if loss is None:
            raise RuntimeError("expected a training loss")
        loss.backward()
        optimizer.step()

        if device.startswith("cuda"):
            torch.cuda.synchronize(device=device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if step_idx >= warmup_steps:
            step_times_ms.append(elapsed_ms)
            losses.append(float(loss.item()))
            final_monitor_rows = model.recompute_monitor_rows()
            if device.startswith("cuda"):
                peak_memory_mb.append(torch.cuda.max_memory_allocated(device=device) / (1024 ** 2))
                peak_reserved_mb.append(torch.cuda.max_memory_reserved(device=device) / (1024 ** 2))

    total_recompute_flops, recompute_by_section = estimate_recompute_flops(
        config,
        batch_size,
        seq_len,
        final_monitor_rows,
    )

    result = {
        "policy": policy,
        "device": device,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_embd": n_embd,
        "avg_step_time_ms": mean(step_times_ms),
        "avg_loss": mean(losses),
        "recompute_flops_total": total_recompute_flops,
        "recompute_flops_mha": recompute_by_section["mha"],
        "recompute_flops_ffn": recompute_by_section["ffn"],
        "monitor_rows": final_monitor_rows,
    }

    if peak_memory_mb:
        result["peak_memory_mb"] = max(peak_memory_mb)
        result["peak_reserved_mb"] = max(peak_reserved_mb)
    else:
        result["peak_memory_mb"] = None
        result["peak_reserved_mb"] = None

    return result


def run_policy_sweep(**kwargs) -> list[dict]:
    return [run_single_policy(policy=policy, **kwargs) for policy in ["none", "mha", "ffn", "both"]]
