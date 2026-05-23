# Online Softmax GPT-2 Lab

This project is a compact, educational GPT-2-style decoder-only transformer written in PyTorch to help you study **Online Softmax from pre-training to inference**.

The code is intentionally small enough to read end-to-end, but it still covers the stack that matters for research:

- a GPT-2-style transformer
- a minimal tokenizer and text dataset pipeline
- next-token pre-training
- inference with a KV cache
- exact causal attention using either:
  - classic materialized softmax
  - memory-aware **Online Softmax**
- a dedicated **2-GPU mental model** showing how per-shard statistics merge exactly

## Why This Project Exists

If you want to understand Online Softmax deeply, you should see it in three places:

1. **Row softmax math**
2. **Attention kernel logic**
3. **Distributed inference / tensor-parallel merge logic**

This project maps directly to that progression.

## Project Layout

```text
OnlineSoftmax/
├── README.md
├── shared/
│   ├── __init__.py
│   └── gpt2.py
├── Tensor Parallelism Inference/
│   ├── README.md
│   └── tensor_parallel_inference.py
├── fsdp_zero_lab/
│   ├── config.py
│   ├── demo.py
│   ├── memory.py
│   ├── simulator.py
│   └── state.py
├── scripts/
│   └── run_hf_tensor_parallel.sh
├── requirements.txt
└── online_softmax_lab/
    ├── __init__.py
    ├── attention.py
    ├── config.py
    ├── data.py
    ├── inference.py
    ├── model.py
    ├── online_softmax.py
    ├── tokenizer.py
    ├── train.py
    ├── two_gpu_demo.py
    └── data/
        └── tiny_corpus.txt
```

## Files To Read First

- `online_softmax_lab/online_softmax.py`
  This is the main teaching file. It contains the heavily commented Online Softmax logic.
- `online_softmax_lab/attention.py`
  This shows how the Online Softmax routine plugs into GPT-2 causal attention.
- `online_softmax_lab/model.py`
  This is the GPT-2-style decoder stack used by pre-training and inference in the
  Online Softmax lab.
- `shared/gpt2.py`
  This holds the shared GPT-2 decoder skeleton that multiple folders build on.
  The common embedding stack, LM head, and MLP live here so the repo can reuse
  one transformer architecture while varying the attention/runtime study.
- `online_softmax_lab/inference.py`
  This shows prefill, decode, and KV cache usage during generation.
- `online_softmax_lab/two_gpu_demo.py`
  This explains the exact merge rule you would use when attention is split across 2 GPUs.
- `Tensor Parallelism Inference/tensor_parallel_inference.py`
  This shows the next step: split actual attention weights across 2 virtual GPUs,
  run prefill/decode, and observe that each GPU stores only its local KV cache.
- `fsdp_zero_lab/demo.py`
  This simulates the FSDP/data-sharding axis of a future 5D training stack and
  compares ZeRO-0, ZeRO-1, and ZeRO-2 memory ownership during one tiny GPT-2
  pre-training step.

## The Key Research Idea

For one query row, normal softmax usually behaves like this:

1. materialize all attention scores
2. compute the row maximum
3. compute exponentials and the denominator
4. normalize

Online Softmax changes the execution pattern:

1. process scores in chunks
2. keep a running row maximum `m`
3. keep a running renormalized denominator `l`
4. keep a running renormalized weighted value accumulator `o`
5. merge new chunks without losing exactness

That lets you avoid fully materializing the `T x T` score matrix in a fused kernel design. The math here is the same principle used by modern memory-efficient attention kernels.

## 2-GPU Mental Model

Imagine attention keys and values are split across 2 GPUs.

For the same query row:

- GPU 0 computes local stats over its local keys:
  - `m0`
  - `l0`
  - `o0`
- GPU 1 computes local stats over its local keys:
  - `m1`
  - `l1`
  - `o1`

Then you merge them exactly:

```text
m = max(m0, m1)
l = exp(m0 - m) * l0 + exp(m1 - m) * l1
o = exp(m0 - m) * o0 + exp(m1 - m) * o1
attn_out = o / l
```

This is the core bridge from local Online Softmax math to distributed inference engineering.

## Tensor-Parallel Inference Demo

If you want to go one level closer to real multi-GPU inference, there is also a
small virtual tensor-parallel demo in [Tensor Parallelism Inference/README.md](</Users/davidbong/Documents/AI_labs/OnlineSoftmax/Tensor%20Parallelism%20Inference/README.md>).

It keeps the scope intentionally narrow:

- split attention heads across 2 ranks
- split `c_attn` and `c_proj` the way tensor-parallel attention usually does
- run prompt prefill and one-token decode
- show that the merged output matches the original layer
- show that the KV cache is sharded by local heads

Run it with:

One-command Hugging Face workflow:

```bash
bash scripts/run_hf_tensor_parallel.sh
```

Lower-level Python entrypoint:

```bash
python3 "Tensor Parallelism Inference/tensor_parallel_inference.py" --attention-backend online
```

## FSDP / ZeRO Training-State Demo

The `fsdp_zero_lab/` folder is a CPU-friendly simulator for the data-sharding
axis of distributed pre-training. It does not launch real distributed workers.
Instead, it runs one small GPT-2 training step, then traces what each virtual
rank would own under ZeRO-0, ZeRO-1, and ZeRO-2.

The active 5D mesh is:

```text
(fsdp, tensor, pipeline, sequence, context)
```

For this lab, only the FSDP axis is active:

```text
fsdp_size = N
tensor_size = pipeline_size = sequence_size = context_size = 1
```

The stages are modeled as:

- **ZeRO-0**: every rank stores full parameters, full gradients, and full Adam
  optimizer state; gradients are all-reduced.
- **ZeRO-1**: every rank stores full parameters and full gradients, but only its
  optimizer-state shard; updated parameter shards are gathered back into full
  replicas after the optimizer step.
- **ZeRO-2**: every rank stores full parameters, reduce-scattered gradient
  shards, and optimizer-state shards; updated parameter shards are gathered back
  into full replicas after the optimizer step.

Run the comparison:

```bash
python3 -m fsdp_zero_lab.demo --zero-stage 0 --fsdp-size 4 --device cpu
python3 -m fsdp_zero_lab.demo --zero-stage 1 --fsdp-size 4 --device cpu
python3 -m fsdp_zero_lab.demo --zero-stage 2 --fsdp-size 4 --device cpu
```

Useful knobs:

```bash
python3 -m fsdp_zero_lab.demo \
  --zero-stage 2 \
  --fsdp-size 4 \
  --steps 1 \
  --seq-len 16 \
  --batch-size 4 \
  --attention-backend online \
  --device cpu
```

Each run writes reports under `outputs/fsdp_zero_lab/<run_name>/`:

- `run_args.json`
- `history.json`
- `memory_report.json`
- `communication_trace.json`
- `lifecycle_trace.json`
- `rank_state_summary.json`
- `model_summary.json`

The simulator also compares the final full parameters against a single-rank
baseline after the same deterministic AdamW update. The expected maximum
parameter difference is `0.0` for these educational runs.

## Install

Create an environment and install PyTorch:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Current requirements:

- `torch`
- `numpy`
- `transformers`
- `huggingface_hub`

## Pre-Training Example

This trains a very small GPT-2-style model on the included toy corpus so you can inspect the code path end-to-end:

```bash
python3 -m online_softmax_lab.train \
  --train-text online_softmax_lab/data/tiny_corpus.txt \
  --output-dir outputs/toy_run \
  --steps 200 \
  --batch-size 8 \
  --seq-len 64 \
  --attention-backend online
```

Notes:

- `--attention-backend naive` uses standard materialized causal softmax.
- `--attention-backend online` uses the exact chunked Online Softmax path.
- The point here is not benchmark speed on a laptop. The point is to understand the math and the execution flow.

### Detailed Pre-Training Walkthrough

The pre-training path in this repo is the simplest place to see where Online Softmax lives during learning.

At each training step:

1. `build_datasets(...)` in `data.py` reads the corpus and tokenizes it.
2. `NextTokenDataset` returns:
   - `x`: the current token window
   - `y`: the same window shifted one token to the right
3. `train.py` calls:

```python
_, loss, _ = model(x, targets=y, attention_backend=args.attention_backend)
```

4. Inside the model, each transformer block calls causal self-attention.
5. Inside `attention.py`, the backend switch chooses:
   - `naive`: full score matrix + normal stable softmax
   - `online`: blockwise `streamed_attention(...)`
6. The loss is backpropagated with:

```python
loss.backward()
optimizer.step()
```

So during pre-training, Online Softmax is not a separate training algorithm. It is the attention execution path used inside every forward pass when `--attention-backend online` is selected.

#### Concrete Pre-Training Example From This Workspace

The included smoke artifacts in `outputs/smoke/` were produced with this tiny configuration:

- `vocab_size = 109`
- `block_size = 16`
- `n_layer = 4`
- `n_head = 4`
- `n_embd = 128`
- `attention_backend = "online"`

The recorded loss history in `outputs/smoke/history.json` shows the training loop behaving as expected:

```text
step 1: train_loss = 4.7149
step 2: train_loss = 4.6781
step 3: train_loss = 4.5962
step 4: train_loss = 4.6432
step 5: train_loss = 4.4971, val_loss = 4.6299
```

That example is useful because it shows the whole path is wired correctly:

- tokenization and dataset creation worked
- the transformer forward pass worked
- Online Softmax attention ran inside training
- gradients flowed through the model
- a checkpoint, tokenizer, config, and history were saved

#### What Online Softmax Is Doing During Pre-Training

For one attention row in one head, the `online` backend does this instead of materializing the full row at once:

1. read one key/value block
2. compute score statistics for that block
3. maintain running row state:
   - `m`: running maximum
   - `l`: renormalized denominator
   - `o`: renormalized weighted value sum
4. merge the next block into that running state exactly
5. produce the same final attention output as standard softmax

The important point is that pre-training still learns with ordinary next-token loss. Online Softmax only changes how the attention softmax is computed inside the forward pass.

#### Compare `online` vs `naive` During Training

If you want to compare both training paths directly, run:

```bash
python3 -m online_softmax_lab.train \
  --train-text online_softmax_lab/data/tiny_corpus.txt \
  --output-dir outputs/train_online \
  --steps 20 \
  --batch-size 4 \
  --seq-len 16 \
  --attention-backend online \
  --device cpu
```

```bash
python3 -m online_softmax_lab.train \
  --train-text online_softmax_lab/data/tiny_corpus.txt \
  --output-dir outputs/train_naive \
  --steps 20 \
  --batch-size 4 \
  --seq-len 16 \
  --attention-backend naive \
  --device cpu
```

Then compare:

- loss curves in each `history.json`
- exported `config.json`
- whether both runs complete cleanly

In this repo, the expectation is not identical training loss at every step, but that both backends are valid causal attention implementations and both support the same training stack.

## Inference Example

After training:

```bash
python3 -m online_softmax_lab.inference \
  --checkpoint outputs/toy_run/checkpoint.pt \
  --prompt "online softmax lets attention" \
  --max-new-tokens 40 \
  --attention-backend online
```

This script demonstrates:

- prompt prefill
- iterative decode
- KV cache reuse
- backend switching between naive attention and Online Softmax attention

### Detailed Inference Walkthrough

Inference is where the difference between **prefill** and **decode** matters most.

In this repo the flow is explicit in `online_softmax_lab/inference.py`:

1. `prefill_prompt(...)`
   - runs the whole prompt through the model once
   - builds a KV cache for every layer
   - samples the first continuation token from the final prompt logits
2. `decode_one_token(...)`
   - feeds only the newest token back into the model
   - reuses cached keys/values from the prompt and prior decode steps
   - appends one new key/value position per layer
3. `generate(...)`
   - performs one prefill pass
   - then loops token-by-token for the remaining decode steps

#### Concrete Inference Example From This Workspace

The smoke checkpoint under `outputs/smoke/checkpoint.pt` can be used immediately:

```bash
python3 -m online_softmax_lab.inference \
  --checkpoint outputs/smoke/checkpoint.pt \
  --prompt "online softmax lets attention" \
  --max-new-tokens 4 \
  --attention-backend online \
  --device cpu
```

For that prompt, the saved tokenizer encodes:

```text
[1, 22, 15, 57, 8]
['<bos>', 'online', 'softmax', 'lets', 'attention']
```

That means the inference engine starts with a prompt length of 5 tokens.

##### Prefill phase for this prompt

During prefill:

- the full 5-token prompt is embedded at once
- each attention layer computes Q/K/V for all 5 prompt positions
- each layer returns cached K/V tensors of length 5
- the logits at the last prompt position are used to sample token 6

##### Decode phase for this prompt

If `--max-new-tokens 4` is used, the remaining generation steps are decode steps:

- decode step 1 inputs only token 6, but attends over cached positions 1..5 plus the new token
- decode step 2 inputs only token 7, but now attends over positions 1..6 plus the new token
- decode step 3 inputs only token 8, again extending the cache

So the expensive work happens once during prefill, and the later steps reuse the cache instead of recomputing the whole prompt every time.

#### One Observed Sample Output

Using the current smoke checkpoint in this workspace, one observed sample run with the `online` backend produced:

```text
online softmax lets attention token does and live
```

One observed sample run with the `naive` backend produced:

```text
online softmax lets attention. when live recompute
```

The exact text can vary between runs because sampling uses `torch.multinomial(...)`, but both commands exercise the same inference stack shape:

- one prompt prefill
- repeated single-token decode
- KV cache reuse
- either naive or Online Softmax attention underneath

#### Compare `online` vs `naive` During Inference

```bash
python3 -m online_softmax_lab.inference \
  --checkpoint outputs/smoke/checkpoint.pt \
  --prompt "online softmax lets attention" \
  --max-new-tokens 4 \
  --attention-backend online \
  --device cpu
```

```bash
python3 -m online_softmax_lab.inference \
  --checkpoint outputs/smoke/checkpoint.pt \
  --prompt "online softmax lets attention" \
  --max-new-tokens 4 \
  --attention-backend naive \
  --device cpu
```

What should stay the same:

- both commands should run successfully
- both should use prefill followed by decode
- both should respect the model `block_size`
- both should produce causal next-token generation

What changes:

- the internal attention implementation
- `naive` materializes the full score row
- `online` merges exact score statistics block-by-block

## 2-GPU Demo

This demo does not require real multi-GPU execution. It shows the exact merge math that a 2-GPU tensor-parallel attention stack would use.

```bash
python3 -m online_softmax_lab.two_gpu_demo
```

The script compares:

- full single-device attention
- Online Softmax chunked attention
- two-shard merged attention statistics

All three should match numerically up to floating-point error.

## What To Study In Order

1. Read `online_softmax.py` top to bottom.
2. Trace how `attention.py` calls the Online Softmax attention function.
3. Run training with `naive`, then with `online`.
4. Run inference and inspect the KV cache flow.
5. Run `two_gpu_demo.py` and verify the exact merge equations.
6. Extend the code toward FlashAttention-style tiling or true distributed tensor parallelism.

## Important Scope Notes

- This is a **research-teaching project**, not an optimized production runtime.
- The tokenizer is intentionally simple so the attention logic stays readable.
- The model is **GPT-2-style**, meaning decoder-only Transformer blocks with causal self-attention, residual paths, MLP, token embeddings, and positional embeddings.
- The Online Softmax implementation is written to be readable and mathematically explicit.
