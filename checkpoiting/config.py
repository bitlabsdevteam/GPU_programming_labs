from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class GPT2CheckpointConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    bias: bool = True
    activation_recompute: str = "none"
    monitor_recompute: bool = False
    trace_recompute: bool = False

    def to_dict(self) -> dict:
        return asdict(self)
