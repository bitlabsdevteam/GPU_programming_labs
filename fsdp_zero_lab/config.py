from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum


class ZeroStage(IntEnum):
    """The ZeRO stages covered by this educational simulator."""

    ZERO_0 = 0
    ZERO_1 = 1
    ZERO_2 = 2

    @classmethod
    def parse(cls, value: int | str | "ZeroStage") -> "ZeroStage":
        if isinstance(value, ZeroStage):
            return value
        try:
            return cls(int(value))
        except ValueError as exc:
            raise ValueError("zero_stage must be one of 0, 1, or 2") from exc


@dataclass(frozen=True)
class ParallelCoordinate:
    fsdp: int
    tensor: int
    pipeline: int
    sequence: int
    context: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class FiveDParallelConfig:
    """
    A 5D mesh descriptor with only the FSDP/data-sharding axis active today.

    The other axes stay explicit so future tensor, pipeline, sequence, and
    context-parallel labs can compose with the same rank-coordinate API.
    """

    fsdp_size: int
    tensor_size: int = 1
    pipeline_size: int = 1
    sequence_size: int = 1
    context_size: int = 1

    def __post_init__(self) -> None:
        sizes = {
            "fsdp_size": self.fsdp_size,
            "tensor_size": self.tensor_size,
            "pipeline_size": self.pipeline_size,
            "sequence_size": self.sequence_size,
            "context_size": self.context_size,
        }
        for name, size in sizes.items():
            if size < 1:
                raise ValueError(f"{name} must be >= 1")

        inactive = {
            "tensor_size": self.tensor_size,
            "pipeline_size": self.pipeline_size,
            "sequence_size": self.sequence_size,
            "context_size": self.context_size,
        }
        active_non_fsdp = {name: size for name, size in inactive.items() if size != 1}
        if active_non_fsdp:
            details = ", ".join(f"{name}={size}" for name, size in active_non_fsdp.items())
            raise ValueError(f"only the FSDP axis is active in this lab; got {details}")

    @property
    def world_size(self) -> int:
        return self.fsdp_size * self.tensor_size * self.pipeline_size * self.sequence_size * self.context_size

    def rank_to_coordinate(self, rank: int) -> ParallelCoordinate:
        if rank < 0 or rank >= self.world_size:
            raise ValueError(f"rank must be in [0, {self.world_size})")

        remainder = rank
        fsdp = remainder % self.fsdp_size
        remainder //= self.fsdp_size
        tensor = remainder % self.tensor_size
        remainder //= self.tensor_size
        pipeline = remainder % self.pipeline_size
        remainder //= self.pipeline_size
        sequence = remainder % self.sequence_size
        remainder //= self.sequence_size
        context = remainder % self.context_size
        return ParallelCoordinate(
            fsdp=fsdp,
            tensor=tensor,
            pipeline=pipeline,
            sequence=sequence,
            context=context,
        )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)
