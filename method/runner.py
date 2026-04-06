"""
KEYDIFF runner: runs the KEYDIFF method on LongBench and saves per-task results.

This script runs KEYDIFF on LongBench tasks and saves results to /home/user/logs/task_<name>_results.json.
Then eval/longbench_eval.py computes scores from these files.
"""

import torch
import json
import os
import sys
from typing import Dict, List, Any, Optional
from datasets import load_dataset
from tqdm import tqdm
import gc

# Add method to path
sys.path.insert(0, "/home/user/method")
from engine import KEYDIFFEngine


# Task-specific configurations
TASK_CONFIG = {
    "narrativeqa": {"subset": "narrativeqa", "metric": "rouge", "max_input": 16000},
    "qasper": {"subset": "qasper", "metric": "f1", "max_input": 16000},
    "multifieldqa_en": {"subset": "multifieldqa_en", "metric": "f1", "max_input": 16000},
    "hotpotqa": {"subset": "hotpotqa", "metric": "f1", "max_input": 16000},
    "2wikimqa": {"subset": "2wikimqa", "metric": "f1", "max_input": 16000},
    "musique": {"subset": "musique", "metric": "f1", "max_input": 16000},
    "gov_report": {"subset": "gov_report", "metric": "rouge", "max_input": 16000},
    "qmsum": {"subset": "qmsum", "metric": "rouge", "max_input": 16000},
    "multi_news": {"subset": "multi_news", "metric": "rouge", "max_input": 16000},
    "trec": {"subset": "trec", "metric": "f1", "max_input": 16000},
    "triviaqa": {"subset": "triviaqa", "metric": "rouge", "max_input": 16000},
    "samsum": {"subset": "samsum", "metric": "rouge", "max_input": 16000},
    "passage_count": {"subset": "passage_count", "metric": "count", "max_input": 16000},
    "passage_retrieval_en": {"subset": "passage_retrieval_en", "metric": "acc", "max_input": 16000},
    "lcc": {"subset": "lcc", "metric": "rouge", "max_input": 16000},
    "repobench_py": {"subset": "repobench_py", "metric": "rouge", "max_input": 16000},
}


def postprocess_qa(prediction: str) -> str:
    prediction = prediction.strip()
    if "Final Answer:" in prediction:
        prediction = prediction.split("Final Answer:")[-1].strip()
    for x in [".", ",", "!", "?", ")", "]", "}"]:
        if prediction.endswith(x):
            prediction = prediction[:-1].strip()
    return prediction


def postprocess_summarization(prediction: str) -> str:
    return prediction.strip()


def compute_metric(prediction: str, answer: Any, metric: str) -> float:
    if metric == "rouge":
        pred_words = set(prediction.lower().split())
        if isinstance(answer, list):
            ans_text = " ".join(answer)
        else:
            ans_text = answer
        ans_words = set(ans_text.lower().split())
        if not ans_words:
            return 0.0
        return len(pred_words & ans_words) / len(ans_words)

    elif metric == "f1":
        pred_tokens = prediction.lower().split()
        if isinstance(answer, list):
            ans_tokens = " ".join(answer).lower().split()
        else:
            ans_tokens = answer.lower().split()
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
        ans = answer.strip().lower()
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


def build_prompt(example: Dict, task_name: str) -> str:
    if task_name in ["narrativeqa", "qasper", "multifieldqa_en"]:
        context = example.get("context", "")
        question = example.get("question", "")
        return f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

    elif task_name in ["hotpotqa", "2wikimqa", "musique"]:
        context = example.get("context", "")
        question = example.get("question", "")
        return f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

    elif task_name in ["gov_report", "qmsum", "multi_news", "samsum"]:
        context = example.get("context", "")
        return f"Document: {context}\n\nSummarize:"

    elif task_name in ["trec", "triviaqa"]:
        context = example.get("context", "")
        question = example.get("question", "")
        return f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

    elif task_name in ["passage_count"]:
        context = example.get("context", "")
        return f"Document: {context}\n\nHow many times is the target phrase mentioned? Count:"

    elif task_name in ["passage_retrieval_en"]:
        context = example.get("context", "")
        question = example.get("question", "")
        return f"Context: {context}\n\nQuestion: {question}\n\nWhich paragraph contains the answer? Paragraph:"

    elif task_name in ["lcc", "repobench_py"]:
        context = example.get("context", "")
        return f"Code: {context}\n\nComplete the code. Expected output:"

    return str(example.get("context", "")) + "\n" + str(example.get("question", ""))


def run_task(
    engine: KEYDIFFEngine,
    task_name: str,
    config: Dict,
    max_new_tokens: int = 128,
    max_examples: Optional[int] = None,
    verbose: bool = False,
) -> List[Dict]:
    """Run KEYDIFF on a single task and return per-example results."""
    print(f"Running task: {task_name}")

    # Try synthetic data first (from /home/user/data), then fall back to HuggingFace
    synthetic_path = f"/home/user/data/synthetic_{task_name}.json"
    if os.path.exists(synthetic_path):
        with open(synthetic_path) as f:
            data = json.load(f)
        print(f"  Using synthetic data: {len(data)} examples")
    else:
        # Fall back to HuggingFace LongBench
        ds = load_dataset("THUDM/LongBench", config["subset"], trust_remote_code=True)
        split = "test" if "test" in ds else list(ds.keys())[0]
        data = ds[split]

    examples_to_eval = min(max_examples or len(data), len(data))
    results = []

    for i in tqdm(range(examples_to_eval), desc=f"{task_name}"):
        example = data[i]
        prompt = build_prompt(example, task_name)

        # Tokenize
        input_ids = engine.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=min(config.get("max_input", 16000), 16000),
        )["input_ids"].to(engine.device)

        try:
            # Generate with KEYDIFF
            generated_ids = engine.generate_blockwise(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
            prediction = engine.tokenizer.decode(generated_ids, skip_special_tokens=True)
        except Exception as e:
            print(f"  Error on example {i}: {e}")
            prediction = ""
            gc.collect()
            torch.cuda.empty_cache()

        # Postprocess
        if config["metric"] in ["f1", "acc"]:
            prediction = postprocess_qa(prediction)
        else:
            prediction = postprocess_summarization(prediction)

        # Get answer (works for both synthetic and LongBench data)
        answer = example.get("answer") or example.get("labels") or ""
        if isinstance(answer, list):
            answer = answer[0] if answer else ""

        # Compute metric
        score = compute_metric(prediction, answer, config["metric"])

        results.append({
            "task": task_name,
            "example_id": i,
            "prediction": prediction,
            "answer": answer if isinstance(answer, str) else str(answer),
            "score": score,
        })

        if verbose and i < 2:
            print(f"  [{i}] Pred: {prediction[:80]}...")
            print(f"  [{i}] Ans:  {str(answer)[:80]}...")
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
    parser.add_argument("--tasks", type=str, default="narrativeqa,qasper,multifieldqa_en,hotpotqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    tasks = args.tasks.split(",")

    print(f"KEYDIFF Runner")
    print(f"  Model: {args.model}")
    print(f"  Budget: {args.budget}")
    print(f"  Block size: {args.block_size}")
    print(f"  Max examples: {args.max_examples or 'all'}")
    print(f"  Recent window: {args.recent_window_pct}")

    # Create engine
    engine = KEYDIFFEngine(
        model_name=args.model,
        budget=args.budget,
        block_size=args.block_size,
        device=args.device,
        recent_window_pct=args.recent_window_pct,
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
            )

            # Save per-task results
            out_path = f"/home/user/logs/task_{task_name}_results.json"
            with open(out_path, "w") as f:
                json.dump(results, f)

            avg = sum(r["score"] for r in results) / len(results)
            task_scores[task_name] = avg
            print(f"  {task_name}: {avg:.4f}")

        except Exception as e:
            print(f"  Error on task {task_name}: {e}")
            import traceback
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()

    # Save summary
    if task_scores:
        task_scores["average"] = sum(task_scores.values()) / len(task_scores)
        summary_path = "/home/user/logs/scores.json"
        with open(summary_path, "w") as f:
            json.dump(task_scores, f, indent=2)
        print(f"\nOverall average: {task_scores['average']:.4f}")
        print(f"Results saved to {summary_path}")


if __name__ == "__main__":
    main()
