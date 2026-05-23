from __future__ import annotations

import math

import torch


def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    row_max = x.max(dim=dim, keepdim=True).values
    x_shifted = x - row_max
    exp_x = torch.exp(x_shifted)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def online_softmax_1d(row: torch.Tensor) -> torch.Tensor:
    """
    Exact softmax for a single row using the classic Online Softmax recurrence.

    The standard numerically stable recipe is:

    1. find the full-row max
    2. subtract it
    3. exponentiate
    4. divide by the denominator

    Online Softmax changes *how* we compute the same result.

    Instead of needing the full row maximum up front, we stream through the row
    from left to right and keep two running statistics:

    - m: the maximum score we have seen so far
    - l: the denominator expressed relative to that running max

    After consuming elements x_0 ... x_i:

    - m_i = max(x_0 ... x_i)
    - l_i = sum_j exp(x_j - m_i)

    When a new score x arrives there are two cases:

    - If x <= m, the max does not change.
      We only add exp(x - m) to the denominator.

    - If x > m, the row reference frame changes.
      All previous exponentials were measured relative to the old max, so we must
      renormalize them into the new frame by multiplying the old denominator by
      exp(old_m - new_m).

    That gives the exact recurrence:

    new_m = max(old_m, x)
    new_l = old_l * exp(old_m - new_m) + exp(x - new_m)

    The result is mathematically identical to normal stable softmax, but now the
    row can be processed as a stream.
    """

    m = torch.tensor(float("-inf"), dtype=row.dtype, device=row.device)
    l = torch.tensor(0.0, dtype=row.dtype, device=row.device)

    for x in row:
        new_m = torch.maximum(m, x)
        l = l * torch.exp(m - new_m) + torch.exp(x - new_m)
        m = new_m

    return torch.exp(row - m) / l


def online_softmax(x: torch.Tensor) -> torch.Tensor:
    """
    Apply Online Softmax along the last dimension.

    This implementation is intentionally explicit and educational rather than
    vectorized for maximum speed. We flatten every leading dimension into a
    batch of independent rows and apply the 1D recurrence above.
    """

    original_shape = x.shape
    rows = x.reshape(-1, x.shape[-1])
    out = torch.empty_like(rows)
    for row_idx in range(rows.shape[0]):
        out[row_idx] = online_softmax_1d(rows[row_idx])
    return out.reshape(original_shape)


def _causal_mask_for_block(
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
) -> torch.Tensor:
    """
    Return True wherever a key is illegally to the right of the query.

    Shapes:
    - query_positions: [Tq]
    - key_positions:   [Tk]
    - result:          [Tq, Tk]
    """

    return key_positions.unsqueeze(0) > query_positions.unsqueeze(1)


def _stats_from_scores(scores: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert a score block into Online Softmax statistics.

    A subtle but important edge case appears under causal masking:
    some query rows may have zero valid keys inside the current block/shard.

    Example:
    - query position = 1
    - current key block covers positions 64..127

    After masking, that row is entirely `-inf`.

    If we naively do:

    - row_max = max(scores)
    - exp(scores - row_max)

    we hit `-inf - (-inf)`, which is `nan`.

    The fix is:

    - detect rows with at least one finite score
    - use a safe placeholder max for empty rows during subtraction
    - force empty-row exponentials, denominators, and numerators to zero

    That preserves the exact Online Softmax merge logic while keeping masked
    blocks numerically well-defined.
    """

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


def local_attention_stats(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    query_positions: torch.Tensor,
    key_offset: int = 0,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the exact Online Softmax statistics for one key/value shard.

    Returned tensors are per-query-row statistics:

    - m: running row max
    - l: running row denominator in the row-max frame
    - o: running row output numerator in the row-max frame

    If you have 2 GPUs and split K/V across them, each GPU can compute these
    three tensors for its own shard independently. The shards can then be merged
    *exactly* without ever materializing the global attention score matrix.
    """

    scores = torch.matmul(q, k.transpose(-2, -1)) * scale

    if causal:
        key_positions = key_offset + torch.arange(k.size(-2), device=q.device)
        illegal = _causal_mask_for_block(query_positions, key_positions)
        scores = scores.masked_fill(illegal.view(1, 1, q.size(-2), k.size(-2)), float("-inf"))

    return _stats_from_scores(scores, v)


def merge_attention_statistics(
    stats: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Merge multiple Online Softmax statistic triplets exactly.

    For 2 GPUs this is the core formula:

    m = max(m0, m1)
    l = exp(m0 - m) * l0 + exp(m1 - m) * l1
    o = exp(m0 - m) * o0 + exp(m1 - m) * o1

    The same recurrence extends naturally to more than 2 shards, so we merge
    them one shard at a time.
    """

    if not stats:
        raise ValueError("expected at least one statistic triplet")

    m, l, o = stats[0]
    for m_next, l_next, o_next in stats[1:]:
        merged_m = torch.maximum(m, m_next)

        # Old contributions were measured relative to m, so convert them into
        # the new merged frame before adding the new shard contributions.
        scale_old = torch.exp(m - merged_m)
        scale_next = torch.exp(m_next - merged_m)

        l = scale_old * l + scale_next * l_next
        o = scale_old.unsqueeze(-1) * o + scale_next.unsqueeze(-1) * o_next
        m = merged_m

    return m, l, o


def streamed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    query_positions: torch.Tensor | None = None,
    key_start_offset: int = 0,
    block_size: int = 64,
) -> torch.Tensor:
    """
    Exact attention using Online Softmax over key/value blocks.

    Shapes:
    - q: [B, H, Tq, Dh]
    - k: [B, H, Tk, Dh]
    - v: [B, H, Tk, Dh]

    This function is the most important teaching bridge in the project.

    Standard attention often materializes the full score tensor [B, H, Tq, Tk].
    That is simple, but it becomes expensive when Tk is large.

    Here we process K/V in chunks:

    1. score the current chunk
    2. compute chunk-local softmax statistics
    3. merge them with the running statistics from previous chunks
    4. keep only the exact row state we still need:
       - m: row max
       - l: row denominator
       - o: row weighted value numerator

    At the end the final attention output is simply:

    output = o / l

    This is the same algebraic idea used by FlashAttention-style kernels, even
    though this implementation is written in a clear PyTorch style for study.
    """

    bsz, n_head, t_q, head_dim = q.shape
    t_k = k.size(-2)
    scale = 1.0 / math.sqrt(head_dim)

    if query_positions is None:
        query_positions = torch.arange(t_q, device=q.device)

    m = torch.full((bsz, n_head, t_q), float("-inf"), dtype=q.dtype, device=q.device)
    l = torch.zeros((bsz, n_head, t_q), dtype=q.dtype, device=q.device)
    o = torch.zeros((bsz, n_head, t_q, head_dim), dtype=q.dtype, device=q.device)

    for block_start in range(0, t_k, block_size):
        block_end = min(block_start + block_size, t_k)
        k_block = k[:, :, block_start:block_end, :]
        v_block = v[:, :, block_start:block_end, :]

        scores_block = torch.matmul(q, k_block.transpose(-2, -1)) * scale

        if causal:
            key_positions = key_start_offset + torch.arange(block_start, block_end, device=q.device)
            illegal = _causal_mask_for_block(query_positions, key_positions)
            scores_block = scores_block.masked_fill(
                illegal.view(1, 1, t_q, block_end - block_start),
                float("-inf"),
            )

        block_m, block_l, block_o = _stats_from_scores(scores_block, v_block)

        new_m = torch.maximum(m, block_m)

        # The row max can increase when we see a "hotter" score in a later block.
        # If that happens, both the old running state and the current block state
        # must be rescaled into the new reference frame before they can be added.
        old_scale = torch.exp(m - new_m)
        block_scale = torch.exp(block_m - new_m)

        l = old_scale * l + block_scale * block_l
        o = old_scale.unsqueeze(-1) * o + block_scale.unsqueeze(-1) * block_o
        m = new_m

    return o / l.unsqueeze(-1)


def two_shard_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    query_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Educational simulation of 2-GPU key/value sharding.

    We split the K/V sequence dimension into two shards, compute local Online
    Softmax statistics for each shard, merge them exactly, and recover the final
    attention output.

    This mirrors the reasoning you would use in tensor-parallel inference when
    different GPUs own different key/value slices.
    """

    if query_positions is None:
        query_positions = torch.arange(q.size(-2), device=q.device)

    scale = 1.0 / math.sqrt(q.size(-1))
    mid = k.size(-2) // 2

    stats_left = local_attention_stats(
        q,
        k[:, :, :mid, :],
        v[:, :, :mid, :],
        scale=scale,
        query_positions=query_positions,
        key_offset=0,
        causal=causal,
    )
    stats_right = local_attention_stats(
        q,
        k[:, :, mid:, :],
        v[:, :, mid:, :],
        scale=scale,
        query_positions=query_positions,
        key_offset=mid,
        causal=causal,
    )

    _, l, o = merge_attention_statistics([stats_left, stats_right])
    return o / l.unsqueeze(-1)
