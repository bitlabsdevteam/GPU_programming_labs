from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from online_softmax_lab.config import GPT2Config
from online_softmax_lab.data import build_datasets
from online_softmax_lab.model import GPT2LMHeadModel

from .config import FiveDParallelConfig, ZeroStage
from .memory import CommunicationEvent, RankMemoryRecord
from .state import (
    TensorInfo,
    build_flat_shards,
    build_virtual_rank_states,
    collect_tensor_infos,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_TEXT = PROJECT_ROOT / "online_softmax_lab" / "data" / "tiny_corpus.txt"


@dataclass
class SimulationResult:
    output_dir: Path
    history: list[dict[str, float]]
    max_parameter_diff_vs_baseline: float
    memory_report: list[dict[str, Any]]
    communication_trace: list[dict[str, Any]]
    rank_state_summary: list[dict[str, Any]]
    lifecycle_trace: list[dict[str, Any]]


def _json_dump(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _cycle_next(iterator: Any, loader: DataLoader) -> tuple[Any, Any, Any]:
    try:
        x, y = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        x, y = next(iterator)
    return x, y, iterator


def _clone_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def _estimate_activation_bytes(*, batch_size: int, seq_len: int, n_layer: int, n_embd: int) -> int:
    # A deliberately simple teaching estimate: each block keeps a residual-sized
    # activation around for backward. Real runtimes hold more tensors, and
    # activation checkpointing would deliberately reduce this term.
    return batch_size * seq_len * n_layer * n_embd * torch.tensor([], dtype=torch.float32).element_size()


def _parameter_bytes(tensors: list[TensorInfo]) -> int:
    return sum(tensor.bytes for tensor in tensors)


def _shard_bytes(total_bytes: int, rank: int, world_size: int) -> int:
    base = total_bytes // world_size
    remainder = total_bytes % world_size
    return base + (1 if rank < remainder else 0)


def _communication_events_for_step(
    *,
    step: int,
    zero_stage: ZeroStage,
    world_size: int,
    parameter_bytes: int,
    gradient_bytes: int,
) -> list[CommunicationEvent]:
    if world_size == 1:
        return []

    events: list[CommunicationEvent] = []
    all_reduce_bytes = int(2 * gradient_bytes * (world_size - 1) / world_size)
    reduce_scatter_bytes = int(gradient_bytes * (world_size - 1) / world_size)
    all_gather_bytes = int(parameter_bytes * (world_size - 1) / world_size)

    if zero_stage == ZeroStage.ZERO_0:
        events.append(
            CommunicationEvent(
                step=step,
                phase="backward",
                collective="all_reduce_gradients",
                bytes_per_rank=all_reduce_bytes,
                description="Every rank starts with full gradients and all-reduces them into identical full replicas.",
            )
        )
    elif zero_stage == ZeroStage.ZERO_1:
        events.extend(
            [
                CommunicationEvent(
                    step=step,
                    phase="backward",
                    collective="all_reduce_gradients",
                    bytes_per_rank=all_reduce_bytes,
                    description="Gradients stay fully replicated so optimizer-state sharding is the only memory saving.",
                ),
                CommunicationEvent(
                    step=step,
                    phase="optimizer",
                    collective="all_gather_updated_parameter_shards",
                    bytes_per_rank=all_gather_bytes,
                    description="Each rank applies its optimizer-state shard, then updated parameter shards are rebuilt as full replicas.",
                ),
            ]
        )
    elif zero_stage == ZeroStage.ZERO_2:
        events.extend(
            [
                CommunicationEvent(
                    step=step,
                    phase="backward",
                    collective="reduce_scatter_gradients",
                    bytes_per_rank=reduce_scatter_bytes,
                    description="The synchronized gradient is reduced and scattered so each rank keeps only its owned shard.",
                ),
                CommunicationEvent(
                    step=step,
                    phase="optimizer",
                    collective="all_gather_updated_parameter_shards",
                    bytes_per_rank=all_gather_bytes,
                    description="Optimizer shards update matching parameter shards, then full parameter replicas are rebuilt.",
                ),
            ]
        )
    return events


def _lifecycle_events_for_step(*, step: int, zero_stage: ZeroStage) -> list[dict[str, int | str]]:
    if zero_stage == ZeroStage.ZERO_0:
        gradient_sync = "all-reduce full gradients on every rank"
        optimizer_update = "each rank applies AdamW with full optimizer state"
        parameter_rebuild = "no parameter gather is needed because all ranks already updated full replicas"
    elif zero_stage == ZeroStage.ZERO_1:
        gradient_sync = "all-reduce full gradients on every rank"
        optimizer_update = "each rank applies AdamW only for its optimizer-state shard"
        parameter_rebuild = "all-gather updated parameter shards back into full parameter replicas"
    else:
        gradient_sync = "reduce-scatter gradients so each rank keeps only its owned shard"
        optimizer_update = "each rank applies AdamW to the parameter shard matching its gradient and optimizer state"
        parameter_rebuild = "all-gather updated parameter shards back into full parameter replicas"

    return [
        {
            "step": step,
            "phase": "forward",
            "description": "run the tiny GPT-2 model on a next-token batch using the selected attention backend",
        },
        {
            "step": step,
            "phase": "loss",
            "description": "compute next-token cross-entropy from the GPT-2 LM head logits",
        },
        {
            "step": step,
            "phase": "backward",
            "description": "backpropagate through the same model graph used by ordinary single-rank training",
        },
        {"step": step, "phase": "gradient_sync", "description": gradient_sync},
        {"step": step, "phase": "optimizer_update", "description": optimizer_update},
        {"step": step, "phase": "parameter_rebuild", "description": parameter_rebuild},
    ]


class ManualAdamW:
    """
    Tiny AdamW implementation used to keep the simulator and baseline identical.

    ZeRO changes which virtual rank owns each optimizer-state slice. It should
    not change the mathematical update, so a shared explicit update rule makes
    the correctness check easy to audit.
    """

    def __init__(
        self,
        named_parameters: list[tuple[str, torch.nn.Parameter]],
        *,
        lr: float,
        weight_decay: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_index = 0
        self.exp_avg = {name: torch.zeros_like(parameter) for name, parameter in named_parameters}
        self.exp_avg_sq = {name: torch.zeros_like(parameter) for name, parameter in named_parameters}

    def step(self, named_parameters: list[tuple[str, torch.nn.Parameter]]) -> None:
        self.step_index += 1
        bias_correction1 = 1.0 - self.beta1**self.step_index
        bias_correction2 = 1.0 - self.beta2**self.step_index

        with torch.no_grad():
            for name, parameter in named_parameters:
                if parameter.grad is None:
                    continue
                grad = parameter.grad
                exp_avg = self.exp_avg[name]
                exp_avg_sq = self.exp_avg_sq[name]

                if self.weight_decay:
                    parameter.mul_(1.0 - self.lr * self.weight_decay)

                exp_avg.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                exp_avg_sq.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)

                denom = exp_avg_sq.sqrt().div_(bias_correction2**0.5).add_(self.eps)
                parameter.addcdiv_(exp_avg, denom, value=-(self.lr / bias_correction1))


class FSDPZeroSimulator:
    def __init__(
        self,
        *,
        zero_stage: int | str | ZeroStage,
        mesh: FiveDParallelConfig,
        device: str,
        attention_backend: str,
        seq_len: int,
        batch_size: int,
        steps: int,
        learning_rate: float,
        weight_decay: float,
        train_text: str | Path = DEFAULT_TRAIN_TEXT,
        n_layer: int = 2,
        n_head: int = 2,
        n_embd: int = 64,
        dropout: float = 0.0,
        vocab_size: int = 512,
        online_softmax_block_size: int = 32,
        seed: int = 1234,
    ):
        self.zero_stage = ZeroStage.parse(zero_stage)
        self.mesh = mesh
        self.device = device
        self.attention_backend = attention_backend
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.steps = steps
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.train_text = Path(train_text)
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.vocab_size = vocab_size
        self.online_softmax_block_size = online_softmax_block_size
        self.seed = seed

    def run(self, output_dir: Path, run_args: dict[str, Any]) -> SimulationResult:
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        output_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(self.seed)

        tokenizer, train_dataset, _ = build_datasets(
            train_text_path=self.train_text,
            seq_len=self.seq_len,
            vocab_size=self.vocab_size,
        )
        loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=False, drop_last=True)
        if len(loader) == 0:
            raise ValueError("training data is too small for the requested batch_size and seq_len")

        config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            block_size=self.seq_len,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_embd=self.n_embd,
            dropout=self.dropout,
            attention_backend=self.attention_backend,
            online_softmax_block_size=self.online_softmax_block_size,
        )

        simulated_model = GPT2LMHeadModel(config).to(self.device)
        initial_state = _clone_state_dict(simulated_model)
        baseline_model = GPT2LMHeadModel(config).to(self.device)
        baseline_model.load_state_dict(initial_state)

        simulated_named_parameters = list(simulated_model.named_parameters())
        baseline_named_parameters = list(baseline_model.named_parameters())
        tensor_infos = collect_tensor_infos(simulated_named_parameters)
        total_parameter_bytes = _parameter_bytes(tensor_infos)
        total_gradient_bytes = total_parameter_bytes
        activation_bytes = _estimate_activation_bytes(
            batch_size=self.batch_size,
            seq_len=self.seq_len,
            n_layer=self.n_layer,
            n_embd=self.n_embd,
        )

        rank_states = build_virtual_rank_states(
            tensors=tensor_infos,
            mesh=self.mesh,
            zero_stage=self.zero_stage,
        )
        shards = build_flat_shards(sum(tensor.numel for tensor in tensor_infos), self.mesh.world_size)

        simulated_optimizer = ManualAdamW(
            simulated_named_parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        baseline_optimizer = ManualAdamW(
            baseline_named_parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        history: list[dict[str, float]] = []
        communication_events: list[CommunicationEvent] = []
        lifecycle_trace: list[dict[str, int | str]] = []
        iterator = iter(loader)

        simulated_model.train()
        baseline_model.train()
        for step in range(1, self.steps + 1):
            x, y, iterator = _cycle_next(iterator, loader)
            x = x.to(self.device)
            y = y.to(self.device)

            simulated_model.zero_grad(set_to_none=True)
            _, sim_loss, _ = simulated_model(x, targets=y, attention_backend=self.attention_backend)
            if sim_loss is None:
                raise RuntimeError("simulated training loss was not produced")
            sim_loss.backward()

            baseline_model.zero_grad(set_to_none=True)
            _, baseline_loss, _ = baseline_model(x, targets=y, attention_backend=self.attention_backend)
            if baseline_loss is None:
                raise RuntimeError("baseline training loss was not produced")
            baseline_loss.backward()

            communication_events.extend(
                _communication_events_for_step(
                    step=step,
                    zero_stage=self.zero_stage,
                    world_size=self.mesh.world_size,
                    parameter_bytes=total_parameter_bytes,
                    gradient_bytes=total_gradient_bytes,
                )
            )

            # The model update is intentionally identical to the single-rank
            # baseline. The ZeRO stage only changes which virtual rank stores
            # each optimizer/gradient slice and which collectives are traced.
            simulated_optimizer.step(simulated_named_parameters)
            baseline_optimizer.step(baseline_named_parameters)
            lifecycle_trace.extend(_lifecycle_events_for_step(step=step, zero_stage=self.zero_stage))

            max_diff = self._max_parameter_diff(simulated_model, baseline_model)
            history.append(
                {
                    "step": float(step),
                    "train_loss": float(sim_loss.item()),
                    "baseline_train_loss": float(baseline_loss.item()),
                    "max_parameter_diff_vs_baseline": float(max_diff),
                }
            )

        max_parameter_diff = self._max_parameter_diff(simulated_model, baseline_model)
        communication_bytes_per_rank = {
            rank: sum(event.bytes_per_rank for event in communication_events) for rank in range(self.mesh.world_size)
        }

        memory_records: list[RankMemoryRecord] = []
        for rank_state, shard in zip(rank_states, shards, strict=True):
            optimizer_multiplier = 2
            if self.zero_stage == ZeroStage.ZERO_0:
                optimizer_bytes = optimizer_multiplier * total_parameter_bytes
                gradient_bytes = total_gradient_bytes
                notes = ["full parameters", "full gradients", "full Adam first/second moments"]
            elif self.zero_stage == ZeroStage.ZERO_1:
                optimizer_bytes = optimizer_multiplier * _shard_bytes(total_parameter_bytes, rank_state.rank, self.mesh.world_size)
                gradient_bytes = total_gradient_bytes
                notes = ["full parameters", "full gradients", "sharded Adam first/second moments"]
            else:
                optimizer_bytes = optimizer_multiplier * _shard_bytes(total_parameter_bytes, rank_state.rank, self.mesh.world_size)
                gradient_bytes = _shard_bytes(total_gradient_bytes, rank_state.rank, self.mesh.world_size)
                notes = ["full parameters", "reduce-scattered gradient shard", "sharded Adam first/second moments"]

            memory_records.append(
                RankMemoryRecord(
                    rank=rank_state.rank,
                    parameter_bytes=total_parameter_bytes,
                    gradient_bytes=gradient_bytes,
                    optimizer_state_bytes=optimizer_bytes,
                    activation_bytes_estimate=activation_bytes,
                    communication_bytes=communication_bytes_per_rank[rank_state.rank],
                    notes=notes + [f"flat shard numel {shard.flat_start}:{shard.flat_end}"],
                )
            )

        memory_report = [record.to_dict() for record in memory_records]
        communication_trace = [event.to_dict() for event in communication_events]
        rank_state_summary = [state.to_dict() for state in rank_states]

        _json_dump(output_dir / "run_args.json", run_args)
        _json_dump(output_dir / "history.json", history)
        _json_dump(output_dir / "memory_report.json", memory_report)
        _json_dump(output_dir / "communication_trace.json", communication_trace)
        _json_dump(output_dir / "lifecycle_trace.json", lifecycle_trace)
        _json_dump(output_dir / "rank_state_summary.json", rank_state_summary)
        _json_dump(
            output_dir / "model_summary.json",
            {
                "gpt2_config": config.to_dict(),
                "parameter_tensors": [tensor.to_dict() for tensor in tensor_infos],
                "total_parameter_bytes": total_parameter_bytes,
                "total_parameter_numel": sum(tensor.numel for tensor in tensor_infos),
                "max_parameter_diff_vs_baseline": max_parameter_diff,
            },
        )

        return SimulationResult(
            output_dir=output_dir,
            history=history,
            max_parameter_diff_vs_baseline=max_parameter_diff,
            memory_report=memory_report,
            communication_trace=communication_trace,
            rank_state_summary=rank_state_summary,
            lifecycle_trace=lifecycle_trace,
        )

    @staticmethod
    def _max_parameter_diff(model: torch.nn.Module, baseline: torch.nn.Module) -> float:
        diffs: list[float] = []
        for (_, left), (_, right) in zip(model.named_parameters(), baseline.named_parameters(), strict=True):
            diffs.append(float((left.detach() - right.detach()).abs().max().item()))
        return max(diffs) if diffs else 0.0
