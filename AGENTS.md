# AGENTS.md

## Purpose

This repository is a compact, educational GPT-2-style decoder-only transformer in PyTorch for studying **Online Softmax from pre-training through inference**.

The project is intentionally small and mathematically explicit. Agents working here should optimize for:

- clarity of the attention math
- explicit prefill/decode inference flow
- educational comments where the logic is subtle
- correctness over micro-optimization

Do not reshape the codebase into a production framework unless the task explicitly asks for that. Readability is part of the deliverable.

## Environment

- Python project with a lightweight dependency surface
- Primary dependency: `torch>=2.2` from [requirements.txt](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/requirements.txt)
- Typical local environment is `.venv`
- Some scripts may emit a PyTorch warning if `numpy` is not installed; this does not currently block the included demos

Recommended setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Repository Layout

- [README.md](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/README.md): project overview, training/inference examples, study order
- [online_softmax_lab/online_softmax.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/online_softmax.py): core Online Softmax math, streamed attention, shard-statistics merge logic
- [online_softmax_lab/attention.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/attention.py): causal self-attention layer, backend switch between naive and online paths, KV-cache update logic
- [online_softmax_lab/model.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/model.py): GPT-2-style decoder blocks, token/position embeddings, LM head, layer-by-layer cache threading
- [online_softmax_lab/inference.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/inference.py): generation entrypoint, prompt prefill, token-by-token decode, sampling
- [online_softmax_lab/train.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/train.py): small-scale next-token training loop, checkpoint/config/tokenizer export
- [online_softmax_lab/data.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/data.py): text loading, train/val split, next-token dataset construction
- [online_softmax_lab/tokenizer.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/tokenizer.py): simple regex tokenizer and vocab serialization
- [online_softmax_lab/two_gpu_demo.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/two_gpu_demo.py): correctness demo for full attention vs streamed attention vs exact two-shard merge
- [online_softmax_lab/data/tiny_corpus.txt](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/data/tiny_corpus.txt): toy training corpus
- [outputs/smoke](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/outputs/smoke): existing smoke checkpoint, tokenizer, config, and history for quick inference validation

## Architectural Ground Truth

### Core model path

1. `train.py` builds datasets with `build_datasets(...)` from `data.py`
2. `SimpleTokenizer` builds a small vocabulary from training text
3. `GPT2Config` defines model shape and attention backend
4. `GPT2LMHeadModel` runs decoder-only transformer blocks
5. Each `Block` uses `CausalSelfAttention` plus MLP
6. `CausalSelfAttention` dispatches to either:
   - `stable_softmax` via the naive materialized score path
   - `streamed_attention` via the Online Softmax path

### Inference path

Inference is explicitly split into two phases in [online_softmax_lab/inference.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/inference.py):

1. `prefill_prompt(...)`
   - runs the full prompt once
   - fills per-layer KV caches
   - samples the first next token from the prompt-final logits
2. `decode_one_token(...)`
   - feeds only the newest token back into the model
   - reuses and extends the cached keys/values
   - samples one new token per step

If you touch inference, preserve this distinction and keep it obvious in both code and comments.

### Online Softmax path

The research-teaching center of the repo is [online_softmax_lab/online_softmax.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/online_softmax.py). Important invariants:

- Online Softmax must remain **exact**, not approximate
- causal masking must stay numerically safe for fully masked blocks
- shard/block merge logic must preserve the `(m, l, o)` recurrence
- educational comments are expected around subtle numerical behavior

## Working Rules For Agents

### Preserve the teaching value

- Prefer explicit tensor flow over clever abstractions
- Add comments where the math, masking, or cache semantics are non-obvious
- Avoid “cleanup” that hides the recurrence or the inference phases
- Do not introduce framework-heavy structure, config systems, or unnecessary helper layers

### Respect the two attention backends

The repo intentionally supports both:

- `naive`: classic materialized causal softmax
- `online`: exact chunked Online Softmax

When changing attention, inference, or training code:

- keep backend selection working
- avoid assumptions that only hold for one backend
- validate both paths if your change could affect either

### Keep outputs separate from source

Generated artifacts belong under `outputs/`:

- `checkpoint.pt`
- `config.json`
- `tokenizer.json`
- `history.json`

Do not hardcode task-specific artifacts into source directories.

### Match the repo’s scope

This is not a benchmark harness or distributed runtime. If asked to extend it:

- prefer minimal, inspectable implementations
- explain the relationship to the existing Online Softmax math
- do not silently replace educational code with opaque optimized kernels

## Commands

### Install dependencies

```bash
pip install -r requirements.txt
```

### Compile the package

```bash
python3 -m compileall online_softmax_lab
```

### Run the merge-correctness demo

```bash
python3 -m online_softmax_lab.two_gpu_demo
```

Expected behavior: both reported max differences should be near zero.

### Train a toy model

```bash
python3 -m online_softmax_lab.train \
  --train-text online_softmax_lab/data/tiny_corpus.txt \
  --output-dir outputs/toy_run \
  --steps 200 \
  --batch-size 8 \
  --seq-len 64 \
  --attention-backend online
```

### Run inference from a checkpoint

```bash
python3 -m online_softmax_lab.inference \
  --checkpoint outputs/toy_run/checkpoint.pt \
  --prompt "online softmax lets attention" \
  --max-new-tokens 40 \
  --attention-backend online
```

### Quick smoke inference using existing artifacts

```bash
python3 -m online_softmax_lab.inference \
  --checkpoint outputs/smoke/checkpoint.pt \
  --prompt "online softmax lets attention" \
  --max-new-tokens 4 \
  --attention-backend online \
  --device cpu
```

Also validate `--attention-backend naive` when inference-related code changes.

## Validation Matrix

Run the smallest relevant checks for the files you touched.

### If you changed `online_softmax.py`

- run `python3 -m compileall online_softmax_lab`
- run `python3 -m online_softmax_lab.two_gpu_demo`
- verify max differences remain near zero

### If you changed `attention.py` or `model.py`

- run `python3 -m compileall online_softmax_lab`
- run `python3 -m online_softmax_lab.two_gpu_demo`
- run inference with both `online` and `naive` backends against `outputs/smoke/checkpoint.pt`

### If you changed `inference.py`

- run `python3 -m compileall online_softmax_lab`
- run inference with both attention backends
- confirm prompt prefill and decode still execute without cache-shape errors

### If you changed `train.py`, `data.py`, or `tokenizer.py`

- run `python3 -m compileall online_softmax_lab`
- run a short training smoke test on the tiny corpus
- confirm `config.json`, `tokenizer.json`, `history.json`, and `checkpoint.pt` are written to the requested output directory

## Known Constraints

- The tokenizer is intentionally simple and lowercases input
- The model is small and educational, not optimized for quality
- There is no formal unit-test suite in the repository today
- Validation relies on compile checks, CLI runs, numerical demo output, and checkpoint-based smoke testing

## Good Change Patterns

- Make prefill and decode behavior explicit when touching inference
- Keep causal masking logic easy to audit
- Preserve exactness when changing Online Softmax recurrences
- Extend README examples if you add a new user-facing workflow
- Add localized comments near tricky numerical or cache code rather than generic top-of-file prose

## Bad Change Patterns

- Replacing readable math with opaque helper stacks
- Mixing generated artifacts into source directories
- Adding backend-specific shortcuts that silently break the other path
- Refactoring away the distinction between prompt prefill and token decode
- Introducing approximations while still describing the implementation as exact

## Suggested Reading Order For New Agents

1. Read [README.md](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/README.md)
2. Read [online_softmax_lab/online_softmax.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/online_softmax.py)
3. Read [online_softmax_lab/attention.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/attention.py)
4. Read [online_softmax_lab/model.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/model.py)
5. Read [online_softmax_lab/inference.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/inference.py)
6. Use [online_softmax_lab/two_gpu_demo.py](/Users/davidbong/Documents/AI_labs/OnlineSoftmax/online_softmax_lab/two_gpu_demo.py) and the smoke checkpoint to verify behavior before and after edits
