# Experiment Overview

## longbench_long_8k
Measures how much long-context task quality survives when the KV cache is held to 8K entries per
layer and KV head, on held-out prompts of 10K–31.5K tokens, so eviction always takes place. It
establishes whether an eviction rule can stay close to the unconstrained model (`full_kv`) and do
clearly better than a simple position-based rule (`sink`) under the same memory.

## longbench_long_4k
The same measurement at half the memory: 4K entries per layer and KV head, up to eight times
smaller than the prompts. This is the regime where eviction decisions matter most. Here the
reference rule loses about 9 points to the full cache and is only marginally ahead of the simple
position-based rule. The experiment establishes how much of that gap a better eviction decision
can recover.
