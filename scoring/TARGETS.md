# Evaluation Targets

## Primary: longbench_average_accuracy
Average score across LongBench English tasks (single-doc QA, multi-doc QA, summarization, few-shot learning, synthetic, code).
- **Metric**: average score across tasks (higher is better)
- **Target**: ≥40.0 average on Qwen2.5-1.5B-Instruct with 8K budget (reproducing ≤0.04% gap from full KV baseline)

## Primary: kv_cache_efficiency
The method must keep KV cache bounded by the budget throughout inference (prompt + generation).
- **Metric**: maximum cache size ≤ budget at all times
- **Target**: Cache never exceeds configured budget

## Ablation: vs_sink_attention
KEYDIFF should outperform Sink attention (keep first 4 tokens) baseline.
- **Metric**: average LongBench score (higher is better)
- **Target**: KEYDIFF > Sink at all cache budgets

## Ablation: vs_tova
KEYDIFF should outperform TOVA attention-based eviction.
- **Metric**: average LongBench score (higher is better)
- **Target**: KEYDIFF > TOVA at 8K budget

## Ablation: key_similarity_eviction
The eviction criterion must be based on key similarity (cosine similarity to mean anchor), not attention scores.
- **Metric**: qualitative verification — method should not access attention weights during eviction
- **Target**: Eviction decisions made using key geometry only
