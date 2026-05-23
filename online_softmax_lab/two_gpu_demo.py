from __future__ import annotations

import torch

from .online_softmax import stable_softmax, streamed_attention, two_shard_attention


def full_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = q.size(-1) ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    t_q = q.size(-2)
    t_k = k.size(-2)
    query_positions = torch.arange(t_q, device=q.device)
    key_positions = torch.arange(t_k, device=q.device)
    illegal = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
    scores = scores.masked_fill(illegal.view(1, 1, t_q, t_k), float("-inf"))
    weights = stable_softmax(scores, dim=-1)
    return torch.matmul(weights, v)


def main() -> None:
    torch.manual_seed(7)

    bsz, heads, seq_len, head_dim = 1, 2, 8, 4
    q = torch.randn(bsz, heads, seq_len, head_dim)
    k = torch.randn(bsz, heads, seq_len, head_dim)
    v = torch.randn(bsz, heads, seq_len, head_dim)

    y_full = full_attention(q, k, v)
    y_online = streamed_attention(q, k, v, causal=True, block_size=3)
    y_two_gpu = two_shard_attention(q, k, v, causal=True)

    print("max |full - online|   =", (y_full - y_online).abs().max().item())
    print("max |full - 2shard|   =", (y_full - y_two_gpu).abs().max().item())
    print("If these are near zero, the Online Softmax merge math is exact.")


if __name__ == "__main__":
    main()

