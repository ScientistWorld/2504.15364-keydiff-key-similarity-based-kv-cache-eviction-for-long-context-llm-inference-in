"""
Full KV baseline runner: runs inference WITHOUT eviction on LongBench.
This is the reference baseline for KEYDIFF comparison.
"""

import torch
import json
import os
import sys
import gc
from typing import Dict, List, Any, Optional

sys.path.insert(0, "/home/user/data")
sys.path.insert(0, "/home/user/method")
from longbench_loader import load_longbench_task, get_prompt_and_answer
from engine import KEYDIFFEngine


TASK_CONFIG = {
    "narrativeqa": {"metric": "rouge", "max_input": 16000},
    "qasper": {"metric": "f1", "max_input": 16000},
    "multifieldqa_en": {"metric": "f1", "max_input": 16000},
    "hotpotqa": {"metric": "f1", "max_input": 16000},
    "2wikimqa": {"metric": "f1", "max_input": 16000},
    "musique": {"metric": "f1", "max_input": 16000},
    "gov_report": {"metric": "rouge", "max_input": 16000},
    "qmsum": {"metric": "rouge", "max_input": 16000},
    "multi_news": {"metric": "rouge", "max_input": 16000},
    "trec": {"metric": "f1", "max_input": 16000},
    "triviaqa": {"metric": "rouge", "max_input": 16000},
    "samsum": {"metric": "rouge", "max_input": 16000},
    "passage_count": {"metric": "count", "max_input": 16000},
    "passage_retrieval_en": {"metric": "acc", "max_input": 16000},
    "lcc": {"metric": "rouge", "max_input": 16000},
    "repobench_py": {"metric": "rouge", "max_input": 16000},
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


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--budget", type=int, default=100000, help="Large budget = no eviction")
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--tasks", type=str,
        default="narrativeqa,hotpotqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py")
    parser.add_argument("--data_dir", type=str, default="/home/user/data/longbench_raw/data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_prefix", type=str, default="full")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",")]

    print(f"Full KV Baseline Runner (no eviction)")
    print(f"  Model: {args.model}")
    print(f"  Budget: {args.budget} (effectively no eviction)")
    print(f"  Data dir: {args.data_dir}")

    # Create KEYDIFF engine with large budget (no eviction)
    engine = KEYDIFFEngine(
        model_name=args.model,
        budget=args.budget,
        block_size=args.block_size,
        device=args.device,
        recent_window_pct=0.0,
    )

    os.makedirs("/home/user/logs", exist_ok=True)

    task_scores = {}
    for task_name in tasks:
        if task_name not in TASK_CONFIG:
            continue

        config = TASK_CONFIG[task_name]

        try:
            examples = load_longbench_task(task_name, data_dir=args.data_dir)
            if args.max_examples is not None:
                examples = examples[:args.max_examples]

            results = []
            for i, example in enumerate(examples):
                info = get_prompt_and_answer(example, task_name)
                prompt = info["prompt"]

                input_ids = engine.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=min(config.get("max_input", 16000), 16000),
                )["input_ids"].to(engine.device)

                try:
                    # Use generate_blockwise but with large budget = no eviction
                    generated_ids = engine.generate_blockwise(
                        input_ids,
                        max_new_tokens=args.max_new_tokens,
                        temperature=0.0,
                    )
                    prediction = engine.tokenizer.decode(generated_ids, skip_special_tokens=True)
                except Exception as e:
                    print(f"  Error on example {i}: {e}")
                    prediction = ""
                    gc.collect()
                    torch.cuda.empty_cache()

                if config["metric"] in ["f1", "acc"]:
                    prediction = postprocess_qa(prediction)

                score = compute_metric(prediction, info["answer"], config["metric"])
                results.append({
                    "task": task_name,
                    "example_id": i,
                    "prediction": prediction,
                    "answer": info["answer"] if isinstance(info["answer"], str) else str(info["answer"]),
                    "score": score,
                })

                if i < 2:
                    print(f"  [{i}] Pred: {prediction[:80]}...")
                    print(f"  [{i}] Ans:  {str(info['answer'])[:80]}...")
                    print(f"  [{i}] Score: {score:.4f}")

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

    if task_scores:
        task_scores["average"] = sum(task_scores.values()) / len(task_scores)
        summary_path = f"/home/user/logs/{args.output_prefix}_scores.json"
        with open(summary_path, "w") as f:
            json.dump(task_scores, f, indent=2)
        print(f"\nOverall average: {task_scores['average']:.4f}")


if __name__ == "__main__":
    main()
