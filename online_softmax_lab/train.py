from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import GPT2Config
from .data import build_datasets
from .model import GPT2LMHeadModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a tiny GPT-2-style model to study Online Softmax.")
    parser.add_argument("--train-text", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--attention-backend", choices=["naive", "online"], default="online")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--online-softmax-block-size", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=512)
    return parser


def evaluate(model: GPT2LMHeadModel, loader: DataLoader, device: str, attention_backend: str) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            _, loss, _ = model(x, targets=y, attention_backend=attention_backend)
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, train_dataset, val_dataset = build_datasets(
        train_text_path=args.train_text,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
    train_iter = iter(train_loader)

    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        block_size=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        attention_backend=args.attention_backend,
        online_softmax_block_size=args.online_softmax_block_size,
    )
    config.save_json(output_dir / "config.json")
    tokenizer.save(output_dir / "tokenizer.json")

    model = GPT2LMHeadModel(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    history: list[dict[str, float]] = []
    model.train()
    for step in range(1, args.steps + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x = x.to(args.device)
        y = y.to(args.device)

        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(x, targets=y, attention_backend=args.attention_backend)
        loss.backward()
        optimizer.step()

        record = {"step": float(step), "train_loss": float(loss.item())}
        if step % args.eval_every == 0 or step == args.steps:
            record["val_loss"] = evaluate(model, val_loader, args.device, args.attention_backend)
            print(
                f"step={step:04d} train_loss={record['train_loss']:.4f} "
                f"val_loss={record['val_loss']:.4f}"
            )
        else:
            print(f"step={step:04d} train_loss={record['train_loss']:.4f}")
        history.append(record)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.to_dict(),
            "tokenizer_path": "tokenizer.json",
        },
        output_dir / "checkpoint.pt",
    )

    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)


if __name__ == "__main__":
    main()

