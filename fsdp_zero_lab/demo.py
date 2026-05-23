from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from .config import FiveDParallelConfig
from .memory import format_bytes
from .simulator import DEFAULT_TRAIN_TEXT, FSDPZeroSimulator, PROJECT_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simulate ZeRO-0/1/2 over the FSDP axis of a 5D parallel mesh.")
    parser.add_argument("--zero-stage", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--fsdp-size", type=int, default=4)
    parser.add_argument("--tensor-size", type=int, default=1)
    parser.add_argument("--pipeline-size", type=int, default=1)
    parser.add_argument("--sequence-size", type=int, default=1)
    parser.add_argument("--context-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--attention-backend", choices=["naive", "online"], default="online")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-text", type=str, default=str(DEFAULT_TRAIN_TEXT))
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=2)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--online-softmax-block-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser


def _args_to_dict(args: argparse.Namespace) -> dict[str, Any]:
    return {key: getattr(args, key) for key in vars(args)}


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "outputs" / "fsdp_zero_lab" / f"zero{args.zero_stage}_fsdp{args.fsdp_size}_{timestamp}"


def main() -> None:
    args = build_parser().parse_args()
    mesh = FiveDParallelConfig(
        fsdp_size=args.fsdp_size,
        tensor_size=args.tensor_size,
        pipeline_size=args.pipeline_size,
        sequence_size=args.sequence_size,
        context_size=args.context_size,
    )
    output_dir = _resolve_output_dir(args)
    run_args = _args_to_dict(args)
    run_args["mesh"] = mesh.to_dict()
    run_args["world_size"] = mesh.world_size

    simulator = FSDPZeroSimulator(
        zero_stage=args.zero_stage,
        mesh=mesh,
        device=args.device,
        attention_backend=args.attention_backend,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        train_text=args.train_text,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        vocab_size=args.vocab_size,
        online_softmax_block_size=args.online_softmax_block_size,
        seed=args.seed,
    )
    result = simulator.run(output_dir=output_dir, run_args=run_args)

    print(f"ZeRO stage                 = {args.zero_stage}")
    print(f"5D mesh world size         = {mesh.world_size}")
    print(f"active axis                = fsdp_size={mesh.fsdp_size}")
    print(f"attention backend          = {args.attention_backend}")
    print(f"steps                      = {args.steps}")
    print(f"max diff vs baseline       = {result.max_parameter_diff_vs_baseline:.3e}")
    print(f"artifacts                  = {result.output_dir}")
    print()
    print("Per-rank training-state memory:")
    for record in result.memory_report:
        print(
            f"  rank {record['rank']}: params={record['parameter_bytes_human']}, "
            f"grads={record['gradient_bytes_human']}, "
            f"optimizer={record['optimizer_state_bytes_human']}, "
            f"comm={format_bytes(int(record['communication_bytes']))}"
        )


if __name__ == "__main__":
    main()
