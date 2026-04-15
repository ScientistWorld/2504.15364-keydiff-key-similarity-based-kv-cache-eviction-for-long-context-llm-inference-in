"""
KEYDIFF runner: runs the KEYDIFF method on LongBench and saves per-task results.

Loads data directly from JSONL files (no datasets library dependency).
Saves results to /home/user/logs/task_<prefix>_<taskname>_results.json.
"""

import torch
import json
import os
import sys
import gc
from typing import Dict, List, Any, Optional

# Add data to path for longbench_loader
sys.path.insert(0, "/home/user/data")
sys.path.insert(0, "/home/user/method")
sys.path.insert(0, "/home/user/eval")
from longbench_loader import load_longbench_task, get_prompt_and_answer
from engine import KEYDIFFEngine
from longbench_metrics import score_prediction


TASK_CONFIG = {
    "narrativeqa": {"metric": "rouge"},
    "qasper": {"metric": "f1"},
    "multifieldqa_en": {"metric": "f1"},
    "hotpotqa": {"metric": "f1"},
    "2wikimqa": {"metric": "f1"},
    "musique": {"metric": "f1"},
    "gov_report": {"metric": "rouge"},
    "qmsum": {"metric": "rouge"},
    "multi_news": {"metric": "rouge"},
    "trec": {"metric": "f1"},
    "triviaqa": {"metric": "rouge"},
    "samsum": {"metric": "rouge"},
    "passage_count": {"metric": "count"},
    "passage_retrieval_en": {"metric": "acc"},
    "lcc": {"metric": "rouge"},
    "repobench_py": {"metric": "rouge"},
}


def _truncate_prompt(tokenizer, prompt: str, max_len: int) -> str:
    """Match LongBench's first-half/last-half truncation strategy."""
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(input_ids) <= max_len:
        return prompt
    half = max_len // 2
    truncated_ids = input_ids[:half] + input_ids[-half:]
    return tokenizer.decode(truncated_ids, skip_special_tokens=True)


def _format_chat_prompt(engine: KEYDIFFEngine, prompt: str) -> str:
    """Wrap prompts for instruct/chat models when chat templating is available."""
    tokenizer = engine.tokenizer
    if hasattr(tokenizer, "apply_chat_template"):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if isinstance(rendered, str):
            return rendered
    return prompt


def run_task(
    engine: KEYDIFFEngine,
    task_name: str,
    config: Dict,
    max_new_tokens: int = 128,
    max_examples: Optional[int] = None,
    verbose: bool = False,
    data_dir: str = "/home/user/data/downloads/longbench/data",
    no_eviction: bool = False,
    input_length: Optional[int] = None,
) -> List[Dict]:
    """Run KEYDIFF on a single LongBench task and return per-example results."""
    print(f"Running task: {task_name}")

    examples = load_longbench_task(task_name, data_dir=data_dir)

    # Limit examples for faster evaluation
    if max_examples is not None:
        examples = examples[:max_examples]

    results = []

    for i, example in enumerate(examples):
        # Build prompt
        info = get_prompt_and_answer(example, task_name)
        prompt = info["prompt"]

        max_len = input_length if input_length is not None else engine.max_input_length
        prompt = _truncate_prompt(engine.tokenizer, prompt, max_len)
        prompt = _format_chat_prompt(engine, prompt)
        input_ids = engine.tokenizer(prompt, return_tensors="pt")["input_ids"].to(engine.device)
        task_max_new_tokens = info.get("max_new_tokens", max_new_tokens)
        if max_new_tokens is not None:
            task_max_new_tokens = min(task_max_new_tokens, max_new_tokens)

        try:
            # Generate with KEYDIFF (or no eviction for full KV baseline)
            if no_eviction:
                generated_ids = engine.generate_no_eviction(
                    input_ids,
                    max_new_tokens=task_max_new_tokens,
                    temperature=0.0,
                )
            else:
                generated_ids = engine.generate_blockwise(
                    input_ids,
                    max_new_tokens=task_max_new_tokens,
                    temperature=0.0,
                )
            prediction = engine.tokenizer.decode(generated_ids, skip_special_tokens=True)
        except Exception as e:
            print(f"  Error on example {i}: {e}")
            import traceback
            traceback.print_exc()
            prediction = ""
            gc.collect()
            torch.cuda.empty_cache()

        score = score_prediction(
            info["dataset"],
            prediction,
            info["answers"],
            all_classes=info["all_classes"],
        )

        results.append({
            "task": task_name,
            "dataset": info["dataset"],
            "example_id": i,
            "prompt_length": input_ids.shape[1],
            "prediction": prediction,
            "answers": info["answers"],
            "all_classes": info["all_classes"],
            "score": score,
            "cache_budget": engine.budget,
            "block_size": engine.block_size,
            "max_new_tokens": task_max_new_tokens,
        })

        if verbose and i < 2:
            print(f"  [{i}] Pred: {prediction[:80]}...")
            print(f"  [{i}] Ans:  {str(info['answer'])[:80]}...")
            print(f"  [{i}] Score: {score:.4f}")

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--recent_window_pct", type=float, default=0.0)
    parser.add_argument("--keydiff_anchor_mode", type=str, default="raw",
        choices=["raw", "normalized"],
        help="KEYDIFF anchor variant: paper reports LongBench with raw-key anchor")
    parser.add_argument("--keydiff_shared_token_indices", action="store_true",
        help="Force all KV heads to keep the same token positions")
    parser.add_argument("--tasks", type=str,
        default="narrativeqa,hotpotqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py")
    parser.add_argument("--data_dir", type=str, default="/home/user/data/downloads/longbench/data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_prefix", type=str, default="keydiff")
    parser.add_argument("--attn_implementation", type=str, default="sdpa",
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Attention backend. SDPA matches the coherent full-KV baseline in this environment.")
    parser.add_argument("--cache_position_mode", type=str, default="compact",
        choices=["compact", "absolute"],
        help="Transformers cache_position convention after eviction; RoPE position_ids always remain absolute.")
    parser.add_argument("--eviction", type=str, default="keydiff",
        choices=["keydiff", "sink"],
        help="Eviction policy: 'keydiff' (KEYDIFF) or 'sink' (StreamingLLM/Sink)")
    parser.add_argument("--sink_tokens", type=int, default=4,
        help="Number of first tokens to keep for sink eviction")
    parser.add_argument("--no_eviction", action="store_true",
        help="Use no-eviction generation (full KV cache, no budget constraint)")
    parser.add_argument("--large_budget", action="store_true",
        help="Use large budget (32K) for no-eviction baseline — bypasses eviction by setting huge budget")
    parser.add_argument("--input_length", type=int, default=None,
        help="Override max input length for testing (truncate prompts to this many tokens)")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",")]

    print(f"Runner (eviction={args.eviction})")
    print(f"  Model: {args.model}")
    print(f"  Budget: {args.budget}")
    print(f"  Block size: {args.block_size}")
    print(f"  Max examples: {args.max_examples or 'all'}")
    print(f"  Recent window: {args.recent_window_pct}")
    print(f"  Eviction: {args.eviction}")
    if args.eviction == "keydiff":
        print(f"  KEYDIFF anchor mode: {args.keydiff_anchor_mode}")
        print(f"  KEYDIFF shared token indices: {args.keydiff_shared_token_indices}")
    if args.eviction == "sink":
        print(f"  Sink tokens: {args.sink_tokens}")
    print(f"  Data dir: {args.data_dir}")
    print(f"  Output prefix: {args.output_prefix}")
    print(f"  Attention implementation: {args.attn_implementation}")
    print(f"  Cache position mode: {args.cache_position_mode}")

    # For full KV baseline: use large budget (32K) so eviction never triggers on our 8K inputs
    # This avoids the OOM issue while still using block-wise processing like KEYDIFF
    if args.large_budget:
        args.budget = 32768
        args.eviction = "keydiff"  # KEYDIFF with huge budget = effectively no eviction

    # Create engine
    engine = KEYDIFFEngine(
        model_name=args.model,
        budget=args.budget,
        block_size=args.block_size,
        device=args.device,
        recent_window_pct=args.recent_window_pct,
        eviction=args.eviction,
        sink_tokens=args.sink_tokens,
        keydiff_anchor_mode=args.keydiff_anchor_mode,
        keydiff_shared_token_indices=args.keydiff_shared_token_indices,
        attn_implementation=args.attn_implementation,
        cache_position_mode=args.cache_position_mode,
    )
    if args.input_length is not None:
        engine.max_input_length = args.input_length
    else:
        engine.max_input_length = getattr(engine.config, "max_position_embeddings", 32768)
    print(f"  Max input length: {engine.max_input_length}")

    os.makedirs("/home/user/logs", exist_ok=True)

    task_scores = {}
    for task_name in tasks:
        if task_name not in TASK_CONFIG:
            print(f"Warning: Unknown task {task_name}")
            continue

        config = TASK_CONFIG[task_name]

        try:
            results = run_task(
                engine, task_name, config,
                max_new_tokens=args.max_new_tokens,
                max_examples=args.max_examples,
                data_dir=args.data_dir,
                no_eviction=args.no_eviction,
                input_length=args.input_length,
            )

            # Save per-task results with correct prefix
            out_path = f"/home/user/logs/task_{args.output_prefix}_{task_name}_results.json"
            with open(out_path, "w") as f:
                json.dump(results, f)

            avg = sum(r["score"] for r in results) / len(results)
            task_scores[task_name] = avg
            print(f"  {task_name}: {avg:.4f} (n={len(results)})")

        except Exception as e:
            print(f"  Error on task {task_name}: {e}")
            import traceback
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()

    # Save summary
    if task_scores:
        task_scores["average"] = sum(task_scores.values()) / len(task_scores)
        summary_path = f"/home/user/logs/{args.output_prefix}_scores.json"
        with open(summary_path, "w") as f:
            json.dump(task_scores, f, indent=2)
        print(f"\nOverall average: {task_scores['average']:.4f}")
        print(f"Results saved to {summary_path}")


if __name__ == "__main__":
    main()
