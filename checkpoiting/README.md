# Activation Recompute Lab

This folder is a small, self-contained GPT-2-style transformer focused only on
activation recomputation during training.

Supported policies:

- `none`: save the usual activations
- `mha`: recompute only the multi-head attention branch during backward
- `ffn`: recompute only the feed-forward branch during backward
- `both`: recompute both branches during backward

The implementation keeps the GPT-2 residual structure explicit:

1. layer norm
2. multi-head causal self-attention
3. residual add
4. layer norm
5. feed-forward network
6. residual add

Checkpointing is applied separately to the attention residual branch and the
FFN residual branch so you can study each tradeoff in isolation.

Run the demo:

```bash
python3 -m checkpoiting.demo --activation-recompute none
python3 -m checkpoiting.demo --activation-recompute mha
python3 -m checkpoiting.demo --activation-recompute ffn
python3 -m checkpoiting.demo --activation-recompute both
```

By default, the demo prints a live trace showing when each block/section runs
in the original forward and when a checkpointed branch is recomputed during
backward. Use `--no-trace-recompute` if you only want the end-of-step summary.


Colab notebook:

- `checkpoiting/activation_recompute_visualizer.ipynb`: benchmarks `none`, `mha`, `ffn`, and `both`, then plots memory use, recomputation FLOPs, step time, and per-block recompute counts.
