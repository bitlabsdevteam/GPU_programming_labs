from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class SectionStats:
    checkpoint_enabled: bool = False
    eager_forward_calls: int = 0
    checkpoint_forward_calls: int = 0
    recompute_calls: int = 0


class ActivationRecomputeMonitor:
    """
    Tracks when checkpointed transformer branches run in the original forward
    and when they are recomputed again during backward.
    """

    def __init__(self, *, enabled: bool, verbose: bool):
        self.enabled = enabled
        self.verbose = verbose
        self._stats: dict[tuple[int, str], SectionStats] = {}

    def reset(self) -> None:
        self._stats.clear()

    def _get_stats(self, layer_idx: int, section: str) -> SectionStats:
        key = (layer_idx, section)
        if key not in self._stats:
            self._stats[key] = SectionStats()
        return self._stats[key]

    def set_checkpoint_policy(self, layer_idx: int, section: str, checkpoint_enabled: bool) -> None:
        if not self.enabled:
            return
        stats = self._get_stats(layer_idx, section)
        stats.checkpoint_enabled = checkpoint_enabled

    def record_eager_forward(self, layer_idx: int, section: str, shape: tuple[int, ...]) -> None:
        if not self.enabled:
            return
        stats = self._get_stats(layer_idx, section)
        stats.eager_forward_calls += 1
        if self.verbose:
            print(f"[forward] block={layer_idx} section={section} mode=eager shape={shape}")

    @contextmanager
    def checkpoint_forward_context(self, layer_idx: int, section: str, shape: tuple[int, ...]):
        if self.enabled:
            stats = self._get_stats(layer_idx, section)
            stats.checkpoint_forward_calls += 1
            if self.verbose:
                print(f"[forward] block={layer_idx} section={section} mode=checkpoint shape={shape}")
        yield

    @contextmanager
    def checkpoint_recompute_context(self, layer_idx: int, section: str, shape: tuple[int, ...]):
        if self.enabled:
            stats = self._get_stats(layer_idx, section)
            stats.recompute_calls += 1
            if self.verbose:
                print(f"[backward-recompute] block={layer_idx} section={section} shape={shape}")
        yield

    def summary_rows(self) -> list[dict[str, int | bool | str]]:
        rows: list[dict[str, int | bool | str]] = []
        for layer_idx, section in sorted(self._stats):
            stats = self._stats[(layer_idx, section)]
            rows.append(
                {
                    "block": layer_idx,
                    "section": section,
                    "checkpointed": stats.checkpoint_enabled,
                    "forward_eager": stats.eager_forward_calls,
                    "forward_checkpoint": stats.checkpoint_forward_calls,
                    "backward_recompute": stats.recompute_calls,
                }
            )
        return rows

    def format_report(self) -> str:
        if not self.enabled:
            return "activation recompute monitor disabled"
        rows = self.summary_rows()
        if not rows:
            return "activation recompute monitor enabled, but no sections were executed"

        lines = ["Activation recompute summary:"]
        for row in rows:
            lines.append(
                "  "
                f"block={row['block']} section={row['section']} checkpointed={row['checkpointed']} "
                f"forward_eager={row['forward_eager']} "
                f"forward_checkpoint={row['forward_checkpoint']} "
                f"backward_recompute={row['backward_recompute']}"
            )
        return "\n".join(lines)
