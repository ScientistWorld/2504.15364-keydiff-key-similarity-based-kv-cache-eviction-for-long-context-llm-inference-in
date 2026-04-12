"""
KEYDIFF runner: runs the KEYDIFF method on LongBench and saves per-task results.

Loads data directly from JSONL files (no datasets library dependency).
Saves results to /home/user/logs/task_keydiff_<taskname>_results.json.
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
from longbench_loader import load_longbench_task, get_prompt_and_answer, TASK_FILES
from engine import KEYDIFFEngine


# Task-specific configurations
# max_input reduced from 16000 to 8192 to prevent OOM on single GPU
TASK_CONFIG = {
    "narrativeqa": {"metric": "rouge", "max_input": 8192},
    "qasper": {"metric": "f1", "max_input": 8192},
    "multifieldqa_en": {"metric": "f1", "max_input": 8192},
    "hotpotqa": {"metric": "f1", "max_input": 8192},
    "2wikimqa": {"metric": "f1", "max_input": 8192},
    "musique": {"metric": "f1", "max_input": 8192},
    "gov_report": {"metric": "rouge", "max_input": 8192},
    "qmsum": {"metric": "rouge", "max_input": 8192},
    "multi_news": {"metric": "rouge", "max_input": 8192},
    "trec": {"metric": "f1", "max_input": 8192},
    "triviaqa": {"metric": "rouge", "max_input": 8192},
    "samsum": {"metric": "rouge", "max_input": 8192},
    "passage_count": {"metric": "count", "max_input": 8192},
    "passage_retrieval_en": {"metric": "acc", "max_input": 8192},
    "lcc": {"metric": "rouge", "max_input": 8192},
    "repobench_py": {"metric": "rouge", "max_input": 8192},
}


def postprocess_qa(prediction: str) -> str:
    prediction = prediction.strip()
    if "Final Answer:" in prediction:
        prediction = prediction.split("Final Answer:")[-1].strip()
    for x in [".", ",", "!", "?", ")", "]", "}"]:
        if prediction.endswith(x):
            prediction = prediction[:-1].strip()
    return prediction


def compute_metric(prediction: str, answer: Any, metric: str) -> float:
    if metric == "rouge":
        pred_words = set(prediction.lower().split())
        if isinstance(answer, list):
            ans_text = " ".join(answer)
        else:
            ans_text = str(answer)
        ans_words = set(ans_text.lower().split())
        if not ans_words:
            return 0.0
        return len(pred_words & ans_words) / len(ans_words)
    elif metric == "f1":
        pred_tokens = prediction.lower().split()
        if isinstance(answer, list):
            ans_tokens = " ".join(answer).lower().split()
        else:
            ans_tokens = str(answer).lower().split()
        if not ans_tokens:
            return 0.0
        common = set(pred_tokens) & set(ans_tokens)
        if not common:
            return 0.0
        precision = len(common) / len(pred_tokens) if pred_tokens else 0
        recall = len(common) / len(ans_tokens)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)
    elif metric == "acc":
        pred = prediction.strip().lower()
        if isinstance(answer, list):
            answer = answer[0] if answer else ""
        ans = str(answer).strip().lower()
        return 1.0 if pred == ans else 0.0
    elif metric == "count":
        import re
        numbers = re.findall(r"\d+", prediction)
        if numbers:
            pred_num = int(numbers[0])
            if isinstance(answer, list):
                ans_num = int(answer[0])
            else:
                ans_num = int(answer)
            return 1.0 if pred_num == ans_num else 0.0
        return 0.0
    return 0.0


def run_task(
    engine: KEYDIFFEngine,
    task_name: str,
    config: Dict,
    max_new_tokens: int = 128,
    max_examples: Optional[int] = None,
    verbose: bool = False,
    data_dir: str = "/home/user/data/longbench_raw/data",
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

        # Tokenize and truncate
        # Use explicit max_length, not truncation=True with max_length default
        max_len = input_length if input_length is not None else min(config.get("max_input", 8192), 8192)
        input_ids = engine.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
        )["input_ids"].to(engine.device)

        try:
            # Generate with KEYDIFF (or no eviction for full KV baseline)
            if no_eviction:
                generated_ids = engine.generate_no_eviction(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                )
            else:
                generated_ids = engine.generate_blockwise(
                    input_ids,
                    max_new_tokens=max_new_tokens,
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

        # Postprocess
        if config["metric"] in ["f1", "acc"]:
            prediction = postprocess_qa(prediction)

        # Compute score
        score = compute_metric(prediction, info["answer"], config["metric"])

        results.append({
            "task": task_name,
            "example_id": i,
            "prompt_length": input_ids.shape[1],
            "prediction": prediction,
            "answer": info["answer"] if isinstance(info["answer"], str) else str(info["answer"]),
            "score": score,
        })

        if verbose and i < 2:
            print(f"  [{i}] Pred: {prediction[:80]}...")
            print(f"  [{i}] Ans:  {str(info['answer'])[:80]}...")
            print(f"  [{i}] Score: {score:.4f}")

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/home/user/shared/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--recent_window_pct", type=float, default=0.0)
    parser.add_argument("--tasks", type=str,
        default="narrativeqa,hotpotqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py")
    parser.add_argument("--data_dir", type=str, default="/home/user/data/longbench_raw/data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_prefix", type=str, default="keydiff")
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
    if args.eviction == "sink":
        print(f"  Sink tokens: {args.sink_tokens}")
    print(f"  Data dir: {args.data_dir}")
    print(f"  Output prefix: {args.output_prefix}")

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
    )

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
