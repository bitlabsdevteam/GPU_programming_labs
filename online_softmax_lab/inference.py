from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import GPT2Config
from .model import GPT2LMHeadModel
from .tokenizer import SimpleTokenizer


def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
    logits = logits / max(temperature, 1e-5)
    if top_k is not None:
        values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        cutoff = values[..., -1, None]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@dataclass
class DecodeState:
    """
    Mutable generation state carried across decode steps.

    Fields:
    - `generated_ids`: full sequence seen so far, including the original prompt
      and every sampled continuation token.
    - `past_kv`: per-layer key/value cache that was built during prompt prefill
      and then extended one token at a time during decode.
    - `next_input_ids`: the token(s) that should be fed into the next decode
      call. In this educational runtime it is usually shape [B, 1].
    """

    generated_ids: torch.Tensor
    past_kv: list[tuple[torch.Tensor, torch.Tensor]]
    next_input_ids: torch.Tensor


@torch.no_grad()
def prefill_prompt(
    model: GPT2LMHeadModel,
    prompt_ids: torch.Tensor,
    *,
    attention_backend: str,
    temperature: float,
    top_k: int | None,
) -> DecodeState:
    """
    Run the full prompt through the model once to initialize the KV cache.

    Prefill is the expensive phase in an autoregressive decoder:

    1. every prompt token is embedded
    2. every layer computes Q/K/V for the entire prompt window
    3. each layer stores the prompt K/V tensors into `past_kv`
    4. only the final prompt position is used for next-token sampling

    After this call the cache already contains the whole prompt history, so
    later decode steps can avoid recomputing attention over old tokens.
    """

    logits, _, past_kv = model(prompt_ids, use_cache=True, attention_backend=attention_backend)
    if past_kv is None:
        raise RuntimeError("prefill expected the model to return a KV cache")

    next_token = sample_next_token(logits[:, -1, :], temperature=temperature, top_k=top_k)
    generated_ids = torch.cat([prompt_ids, next_token], dim=1)
    return DecodeState(generated_ids=generated_ids, past_kv=past_kv, next_input_ids=next_token)


@torch.no_grad()
def decode_one_token(
    model: GPT2LMHeadModel,
    state: DecodeState,
    *,
    attention_backend: str,
    temperature: float,
    top_k: int | None,
) -> DecodeState:
    """
    Decode exactly one new token while reusing the prompt/history KV cache.

    Decode is cheap relative to prefill because the query length is now one.
    The model still attends over the entire cached history, but it only
    projects and processes the newly sampled token at the current time step.
    """

    logits, _, past_kv = model(
        state.next_input_ids,
        past_kv=state.past_kv,
        use_cache=True,
        attention_backend=attention_backend,
    )
    if past_kv is None:
        raise RuntimeError("decode expected the model to return an updated KV cache")

    next_token = sample_next_token(logits[:, -1, :], temperature=temperature, top_k=top_k)
    generated_ids = torch.cat([state.generated_ids, next_token], dim=1)
    return DecodeState(generated_ids=generated_ids, past_kv=past_kv, next_input_ids=next_token)


@torch.no_grad()
def generate(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    attention_backend: str,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """
    Minimal GPT-2 inference engine with explicit prefill and decode phases.

    Generation is intentionally written as two separate phases because that is
    how real decoder runtimes are engineered:

    1. `prefill_prompt`
       Runs the *entire* prompt once. This fills each layer's KV cache with the
       prompt history and produces logits for the last prompt position.

    2. `decode_one_token`
       Replays only the newest token against the cached history. Every decode
       step appends one more K/V entry per layer and samples the next token.

    The code below favors visibility over cleverness so the user can trace the
    inference stack from the CLI entrypoint down to the attention kernel.
    """
    if max_new_tokens <= 0:
        return input_ids

    state = prefill_prompt(
        model,
        input_ids,
        attention_backend=attention_backend,
        temperature=temperature,
        top_k=top_k,
    )

    for _ in range(max_new_tokens - 1):
        if state.generated_ids.size(1) >= model.config.block_size:
            break
        state = decode_one_token(
            model,
            state,
            attention_backend=attention_backend,
            temperature=temperature,
            top_k=top_k,
        )

    return state.generated_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run GPT-2-style inference with KV cache reuse.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--attention-backend", choices=["naive", "online"], default="online")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = GPT2Config(**checkpoint["config"])

    model = GPT2LMHeadModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(args.device)
    model.eval()

    tokenizer_path = checkpoint_path.parent / checkpoint.get("tokenizer_path", "tokenizer.json")
    tokenizer = SimpleTokenizer.load(tokenizer_path)

    prompt_ids = tokenizer.encode(args.prompt, add_bos=True, add_eos=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)

    output_ids = generate(
        model,
        input_ids,
        max_new_tokens=args.max_new_tokens,
        attention_backend=args.attention_backend,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
