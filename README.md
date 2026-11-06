# KeyDiff: Key Similarity-Based KV Cache Eviction for Long-Context LLM Inference in Resource-Constrained Environments

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2504.15364"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2504.15364-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2504.15364](https://arxiv.org/abs/2504.15364) |
|:---|:---|
| **Domain** | LLM Inference / Efficient NLP |
| **TL;DR** | KEYDIFF evicts KV cache entries based on key similarity to the mean, outperforming attention-based eviction methods while enabling FlashAttention compatibility. |

## Summary

KV cache eviction policies determine which tokens to keep in memory during LLM inference on long contexts. KEYDIFF is a training-free method that evicts tokens with keys most similar to the mean key vector (most redundant), keeping distinctive tokens. This exploits the observation that geometrically distinctive keys receive higher attention scores. Under block-wise inference with strict cache budgets, KEYDIFF achieves near non-evicting baseline performance (≤0.04% drop at 8K budget) on LongBench, outperforming attention-based methods (H2O, TOVA, SnapKV) and reducing inference latency by up to 30%.

## Problem

When running large language models (LLMs) on long documents in memory-constrained environments (e.g., edge devices), the KV cache — which stores key-value states for all previously processed tokens — grows linearly with input length and can exceed available memory. How can we decide which cached tokens to evict (remove) while preserving the most important information for accurate generation?

## The paper's method

KEYDIFF is a training-free KV cache eviction method that selects which tokens to retain in the KV cache based on key similarity (cosine similarity between cached key vectors and their mean). The insight is that keys with low cosine similarity to the mean (i.e., geometrically distinctive keys) tend to receive higher attention scores.

## Key results of the paper

- **LongBench (Llama 3.2-3B, 8K cache, B=128):** KEYDIFF average ~45.78 vs Full ~45.87 (≤0.04% drop)
- **LongBench (Llama 3.2-3B, 6K cache, B=128):** KEYDIFF average ~45.27 vs Full ~45.87 (~1.5% drop, 33% compression)
- **KEYDIFF vs competitors:** Outperforms H2O, TOVA, SnapKV, Sink attention across most cache budgets
- **Latency:** Up to 30% TTFT reduction vs attention-based eviction methods

## Run it

```bash
pip install sciworld
sw research 2504.15364 --mode innovate --agent claude-code
sw evaluate 2504.15364
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

