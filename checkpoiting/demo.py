from __future__ import annotations

import argparse

import torch

from .config import GPT2CheckpointConfig
from .model import GPT2LMHeadModel, VALID_RECOMPUTE_POLICIES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a tiny GPT-2 forward/backward step with selective activation recomputation."
    )
    parser.add_argument("--activation-recompute", choices=sorted(VALID_RECOMPUTE_POLICIES), default="none")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--monitor-recompute", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trace-recompute", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = GPT2CheckpointConfig(
        vocab_size=args.vocab_size,
        block_size=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        activation_recompute=args.activation_recompute,
        monitor_recompute=args.monitor_recompute,
        trace_recompute=args.trace_recompute,
    )

    model = GPT2LMHeadModel(config).to(args.device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    input_ids = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=args.device)
    targets = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=args.device)

    optimizer.zero_grad(set_to_none=True)
    model.reset_recompute_monitor()
    _, loss = model(input_ids, targets=targets)
    if loss is None:
        raise RuntimeError("expected a training loss")
    loss.backward()
    optimizer.step()

    print(f"activation_recompute={config.activation_recompute}")
    print(f"loss={loss.item():.4f}")
    print(model.format_recompute_report())
    print("completed one GPT-2 forward/backward step")


if __name__ == "__main__":
    main()
