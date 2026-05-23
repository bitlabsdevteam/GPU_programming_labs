# Tensor Parallelism Inference

This folder simulates **Hugging Face GPT-2 inference with tensor-parallel heads and HBM/SRAM memory flow**.

The script downloads a real `gpt2` snapshot from Hugging Face, converts those weights into the local educational GPT-2 implementation, and then runs a virtual 2-rank tensor-parallel prefill/decode path. The goal is not a distributed runtime; it is a reproducible research trace with inspectable memory movement and parity checks.

## Requirements

Install the project dependencies:

```bash
pip install -r requirements.txt
```

The Hugging Face path needs:

- `transformers`
- `huggingface_hub`
- `torch`

When you run the command without `--local-files-only`, the script uses Hugging Face Hub to fetch the model snapshot into the local cache first. After that, model and tokenizer loading happen from the cached snapshot directory.

## Memory Model

The simulator uses these names consistently:

- `DISK`: Hugging Face cached checkpoint files
- `CPU`: checkpoint tensors materialized by `from_pretrained`
- `HBM`: persistent accelerator memory for converted weights and KV cache
- `SRAM`: temporary on-chip staging for the tensors used by the current compute step

Startup is traced as:

1. Hugging Face snapshot download into the local cache directory
2. `DISK -> CPU` for cached checkpoint tensors
3. `CPU -> HBM` for converted local model weights

Inference is traced as:

1. prefill reads prompt token ids from CPU
2. touched token and position embedding rows are staged `HBM -> SRAM`
3. each layer writes prompt K/V into HBM
4. decode feeds only the newest token
5. old HBM KV cache is staged for append, updated K/V is written back to HBM
6. attention stages K/V from HBM into SRAM during scoring

For `naive` attention, each rank loads its full local K/V history. For `online` attention, each rank loads K/V blocks matching `--online-softmax-block-size` and merges them with the exact Online Softmax recurrence.

## Tensor Parallel Layout

The virtual tensor-parallel split is fixed at 2 ranks:

- attention `c_attn` is split by Q/K/V output heads
- each rank owns a local head slice and a local KV-cache shard
- attention `c_proj` is split by input features
- MLP `c_fc` is split by output features
- MLP `c_proj` is split by input features

Communication is represented by summing partial `c_proj` outputs after attention and after the MLP.

## Validation Story

The script always checks Hugging Face parity against the converted local model on the `naive` backend:

- prompt logits: HF direct vs local converted
- one-token decode logits: HF direct vs local converted
- prompt and decode KV cache tensors per layer

It also checks:

- converted local `naive` prompt logits vs converted local `online` prompt logits
- full local model logits vs the tensor-parallel HBM/SRAM simulation
- merged tensor-parallel KV cache vs full local KV cache

In `float32`, the HF direct and local `naive` logits should be very close, with a target max absolute logit difference around `1e-5`.

The run also writes a research artifact directory containing:

- `run_args.json`
- `metrics.json`
- `startup_trace.json`
- `prefill_trace.json`
- `decode_trace.json`
- `generated_text.txt`

## Run

Single-command wrapper that prepares `.venv`, installs dependencies, and launches the Hugging Face simulator:

```bash
bash scripts/run_hf_tensor_parallel.sh
```

Naive backend, exact HF parity target:

```bash
python3 "Tensor Parallelism Inference/tensor_parallel_inference.py" \
  --hf-model-id gpt2 \
  --prompt "online softmax lets attention" \
  --attention-backend naive \
  --device cpu \
  --max-new-tokens 2
```

Online backend, using the same converted HF-backed local model:

```bash
python3 "Tensor Parallelism Inference/tensor_parallel_inference.py" \
  --hf-model-id gpt2 \
  --prompt "online softmax lets attention" \
  --attention-backend online \
  --device cpu \
  --max-new-tokens 2 \
  --online-softmax-block-size 64
```

Useful trace controls:

```bash
python3 "Tensor Parallelism Inference/tensor_parallel_inference.py" \
  --hf-model-id gpt2 \
  --prompt "online softmax lets attention" \
  --attention-backend online \
  --device cpu \
  --max-trace-events 40 \
  --dtype float32
```

Useful cache and artifact controls:

```bash
python3 "Tensor Parallelism Inference/tensor_parallel_inference.py" \
  --hf-model-id gpt2 \
  --hf-cache-dir outputs/hf_cache \
  --output-dir outputs/hf_tensor_parallel/paper_run \
  --prompt "online softmax lets attention" \
  --attention-backend online \
  --device cpu
```

If you already downloaded the snapshot and want a fully offline rerun:

```bash
python3 "Tensor Parallelism Inference/tensor_parallel_inference.py" \
  --hf-model-id gpt2 \
  --local-files-only \
  --prompt "online softmax lets attention" \
  --attention-backend naive \
  --device cpu
```
