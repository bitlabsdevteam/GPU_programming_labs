from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch

from .config import FiveDParallelConfig, ZeroStage


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    numel: int
    dtype: str
    element_size: int
    flat_start: int
    flat_end: int

    @property
    def bytes(self) -> int:
        return self.numel * self.element_size

    def to_dict(self) -> dict[str, int | str | tuple[int, ...]]:
        data = asdict(self)
        data["bytes"] = self.bytes
        return data


@dataclass(frozen=True)
class ShardRange:
    rank: int
    flat_start: int
    flat_end: int

    @property
    def numel(self) -> int:
        return max(0, self.flat_end - self.flat_start)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass
class VirtualRankState:
    rank: int
    coordinate: dict[str, int]
    parameter_view: str
    gradient_view: str
    optimizer_state_view: str
    owned_parameter_numel: int
    owned_gradient_numel: int
    owned_optimizer_state_numel: int
    owned_parameter_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, int | str | list[str] | dict[str, int]]:
        return asdict(self)


def collect_tensor_infos(named_parameters: list[tuple[str, torch.nn.Parameter]]) -> list[TensorInfo]:
    infos: list[TensorInfo] = []
    cursor = 0
    for name, parameter in named_parameters:
        numel = parameter.numel()
        info = TensorInfo(
            name=name,
            shape=tuple(parameter.shape),
            numel=numel,
            dtype=str(parameter.dtype).replace("torch.", ""),
            element_size=parameter.element_size(),
            flat_start=cursor,
            flat_end=cursor + numel,
        )
        infos.append(info)
        cursor += numel
    return infos


def build_flat_shards(total_numel: int, world_size: int) -> list[ShardRange]:
    base = total_numel // world_size
    remainder = total_numel % world_size
    shards: list[ShardRange] = []
    cursor = 0
    for rank in range(world_size):
        width = base + (1 if rank < remainder else 0)
        shards.append(ShardRange(rank=rank, flat_start=cursor, flat_end=cursor + width))
        cursor += width
    return shards


def tensor_names_overlapping_shard(tensors: list[TensorInfo], shard: ShardRange) -> list[str]:
    names: list[str] = []
    for tensor in tensors:
        if tensor.flat_start < shard.flat_end and shard.flat_start < tensor.flat_end:
            names.append(tensor.name)
    return names


def build_virtual_rank_states(
    *,
    tensors: list[TensorInfo],
    mesh: FiveDParallelConfig,
    zero_stage: ZeroStage,
) -> list[VirtualRankState]:
    total_numel = sum(tensor.numel for tensor in tensors)
    shards = build_flat_shards(total_numel, mesh.world_size)
    states: list[VirtualRankState] = []

    for shard in shards:
        owns_optimizer = zero_stage in {ZeroStage.ZERO_1, ZeroStage.ZERO_2}
        shards_gradients = zero_stage == ZeroStage.ZERO_2
        states.append(
            VirtualRankState(
                rank=shard.rank,
                coordinate=mesh.rank_to_coordinate(shard.rank).to_dict(),
                parameter_view="full replica",
                gradient_view="owned shard" if shards_gradients else "full replica",
                optimizer_state_view="owned shard" if owns_optimizer else "full replica",
                # Parameters are logically updated by shard in ZeRO-1/2, but
                # this lab keeps the full parameter replica materialized on
                # every virtual rank because ZeRO-3 is intentionally out of scope.
                owned_parameter_numel=total_numel,
                owned_gradient_numel=shard.numel if shards_gradients else total_numel,
                owned_optimizer_state_numel=shard.numel if owns_optimizer else total_numel,
                owned_parameter_names=tensor_names_overlapping_shard(tensors, shard),
            )
        )
    return states
