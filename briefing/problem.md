# Problem Definition

## Research Question

When a large language model reads a long document on a memory-constrained device, the key-value
(KV) cache, which holds the keys and values of every processed token, grows linearly with the
input and soon exceeds the memory available. The prompt can therefore only be processed in
blocks, and after every block (and every generated token) the cache must be cut back to a fixed
number of entries. Which cached entries should be kept, and which evicted, so that the model still
answers as well as it would with the full cache?

## Why It Matters

On phones and edge hardware the KV cache cannot hold long contexts. The eviction decision is
irreversible: an evicted token is gone. It must also be made with only part of the prompt seen,
because later blocks and the question may arrive after the evidence. A better eviction rule
gives more accurate answers at the same memory.

## Success Criteria

A successful method:
1. Never keeps more than the fixed number of cache entries (per layer and KV head) after any
   eviction step, during both prompt processing and generation.
2. Needs no training and does not change the model.
3. Works block-wise: decisions are made as the prompt streams in, without the full prompt.
4. Answers long-context tasks (question answering over one or many documents, summarisation,
   few-shot learning, retrieval, code completion) nearly as well as the unconstrained model. It
   also clearly beats simple position-based rules at the same memory, especially under tight
   budgets.
