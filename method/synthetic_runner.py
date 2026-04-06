"""
Synthetic runner: runs KEYDIFF on synthetic long-context evaluation data.

This validates KEYDIFF's core mechanism using controlled synthetic examples
where ground truth is known. The synthetic data tests:
1. KEYDIFF correctly preserves distinctive tokens
2. Block-wise inference works correctly
3. KV cache eviction doesn't corrupt generation

Data is loaded from pre-generated synthetic files in /home/user/data/synthetic_*.json
"""

import torch
import json
import os
import sys
from typing import Dict, List
from tqdm import tqdm
import gc

sys.path.insert(0, "/home/user/method")
from engine import KEYDIFFEngine


def run_synthetic_task(
    engine: KEYDIFFEngine,
    task_name: str,
    max_new_tokens: int = 32,
    max_examples: int = 5,
) -> List[Dict]:
    """Run KEYDIFF on a synthetic task and validate correctness."""
    print(f"Running synthetic task: {task_name}")

    # Load pre-generated synthetic data (generated with fixed seed)
    synthetic_path = f"/home/user/data/synthetic_{task_name}.json"
    if not os.path.exists(synthetic_path):
        print(f"  Warning: {synthetic_path} not found, skipping")
        return []

    with open(synthetic_path) as f:
        examples = json.load(f)

    examples = examples[:max_examples]

    results = []
    for i, example in enumerate(tqdm(examples, desc=f"{task_name}")):
        prompt = f"Context: {example['context']}\n\nQuestion: {example['question']}\n\nAnswer:"

        input_ids = engine.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=min(example.get('length', 8192) + 200,
                          engine.model.config.max_position_embeddings - 200),
        )["input_ids"].to(engine.device)

        try:
            generated_ids = engine.generate_blockwise(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
            prediction = engine.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        except Exception as e:
            print(f"  Error on example {i}: {e}")
            prediction = ""
            gc.collect()
            torch.cuda.empty_cache()

        answer = example.get("answer", example.get("target_token", ""))

        # Check if prediction contains the answer token
        correct = 1.0 if answer in prediction else 0.0

        results.append({
            "task": task_name,
            "example_id": i,
            "prompt_length": input_ids.shape[1],
            "prediction": prediction,
            "answer": answer,
            "correct": correct,
        })

    return results


def run_synthetic_baseline(
    engine: KEYDIFFEngine,
    task_name: str,
    max_new_tokens: int = 32,
    max_examples: int = 5,
) -> List[Dict]:
    """Run WITHOUT eviction (full KV cache) for comparison."""
    print(f"Running baseline (no eviction): {task_name}")

    synthetic_path = f"/home/user/data/synthetic_{task_name}.json"
    if not os.path.exists(synthetic_path):
        print(f"  Warning: {synthetic_path} not found, skipping")
        return []

    with open(synthetic_path) as f:
        examples = json.load(f)

    examples = examples[:max_examples]

    results = []
    for i, example in enumerate(tqdm(examples, desc=f"baseline_{task_name}")):
        prompt = f"Context: {example['context']}\n\nQuestion: {example['question']}\n\nAnswer:"

        input_ids = engine.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=min(example.get('length', 8192) + 200,
                          engine.model.config.max_position_embeddings - 200),
        )["input_ids"].to(engine.device)

        try:
            generated_ids = engine.generate_no_eviction(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
            prediction = engine.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        except Exception as e:
            print(f"  Error on example {i}: {e}")
            prediction = ""
            gc.collect()
            torch.cuda.empty_cache()

        answer = example.get("answer", example.get("target_token", ""))
        correct = 1.0 if answer in prediction else 0.0

        results.append({
            "task": task_name,
            "example_id": i,
            "prompt_length": input_ids.shape[1],
            "prediction": prediction,
            "answer": answer,
            "correct": correct,
        })

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/home/user/shared/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--max_examples", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--tasks", type=str, default="narrativeqa,qasper,multifieldqa_en,hotpotqa,gov_report,qmsum,samsum,lcc")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--baseline", action="store_true", help="Run baseline (no eviction)")
    args = parser.parse_args()

    tasks = args.tasks.split(",")

    print(f"KEYDIFF Synthetic Runner")
    print(f"  Model: {args.model}")
    print(f"  Budget: {args.budget}")
    print(f"  Block size: {args.block_size}")
    print(f"  Max examples: {args.max_examples}")
    print(f"  Baseline mode: {args.baseline}")

    # Create engine
    engine = KEYDIFFEngine(
        model_name=args.model,
        budget=args.budget,
        block_size=args.block_size,
        device=args.device,
    )

    os.makedirs("/home/user/logs", exist_ok=True)

    task_scores = {}
    for task_name in tasks:
        try:
            if args.baseline:
                results = run_synthetic_baseline(
                    engine, task_name,
                    max_new_tokens=args.max_new_tokens,
                    max_examples=args.max_examples,
                )
            else:
                results = run_synthetic_task(
                    engine, task_name,
                    max_new_tokens=args.max_new_tokens,
                    max_examples=args.max_examples,
                )

            prefix = "baseline" if args.baseline else "keydiff"
            out_path = f"/home/user/logs/task_{prefix}_{task_name}_results.json"
            with open(out_path, "w") as f:
                json.dump(results, f)

            avg = sum(r["correct"] for r in results) / len(results)
            task_scores[task_name] = avg
            print(f"  {task_name}: {avg:.4f}")

        except Exception as e:
            print(f"  Error on task {task_name}: {e}")
            import traceback
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()

    if task_scores:
        task_scores["average"] = sum(task_scores.values()) / len(task_scores)
        prefix = "baseline" if args.baseline else "keydiff"
        summary_path = f"/home/user/logs/{prefix}_scores.json"
        with open(summary_path, "w") as f:
            json.dump(task_scores, f, indent=2)
        print(f"\nOverall average: {task_scores['average']:.4f}")


if __name__ == "__main__":
    main()
