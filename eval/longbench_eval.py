"""
LongBench evaluation for KEYDIFF.

This module loads LongBench data and computes evaluation metrics.
It expects pre-generated results (predictions) and computes accuracy scores.

Usage:
    python -m eval.longbench_eval --load-results /path/to/results.json --output scores.json
"""

import json
import os
import sys
from typing import Dict, List, Any, Optional
from datasets import load_dataset
from tqdm import tqdm


# Task-specific configurations for LongBench
TASK_CONFIG = {
    "narrativeqa": {
        "dataset": "THUDM/LongBench",
        "subset": "narrativeqa",
        "metric": "rouge",
        "max_input": 16000,
        "description": "NarrativeQA single-doc QA",
    },
    "qasper": {
        "dataset": "THUDM/LongBench",
        "subset": "qasper",
        "metric": "f1",
        "max_input": 16000,
        "description": "Qasper single-doc QA",
    },
    "multifieldqa_en": {
        "dataset": "THUDM/LongBench",
        "subset": "multifieldqa_en",
        "metric": "f1",
        "max_input": 16000,
        "description": "MultiFieldQA English",
    },
    "hotpotqa": {
        "dataset": "THUDM/LongBench",
        "subset": "hotpotqa",
        "metric": "f1",
        "max_input": 16000,
        "description": "HotpotQA multi-doc QA",
    },
    "2wikimqa": {
        "dataset": "THUDM/LongBench",
        "subset": "2wikimqa",
        "metric": "f1",
        "max_input": 16000,
        "description": "2WikiMQA multi-doc QA",
    },
    "musique": {
        "dataset": "THUDM/LongBench",
        "subset": "musique",
        "metric": "f1",
        "max_input": 16000,
        "description": "MuSiQue multi-doc QA",
    },
    "gov_report": {
        "dataset": "THUDM/LongBench",
        "subset": "gov_report",
        "metric": "rouge",
        "max_input": 16000,
        "description": "GovReport summarization",
    },
    "qmsum": {
        "dataset": "THUDM/LongBench",
        "subset": "qmsum",
        "metric": "rouge",
        "max_input": 16000,
        "description": "QMSum summarization",
    },
    "multi_news": {
        "dataset": "THUDM/LongBench",
        "subset": "multi_news",
        "metric": "rouge",
        "max_input": 16000,
        "description": "Multi-News summarization",
    },
    "trec": {
        "dataset": "THUDM/LongBench",
        "subset": "trec",
        "metric": "f1",
        "max_input": 16000,
        "description": "TREC few-shot learning",
    },
    "triviaqa": {
        "dataset": "THUDM/LongBench",
        "subset": "triviaqa",
        "metric": "rouge",
        "max_input": 16000,
        "description": "TriviaQA few-shot",
    },
    "samsum": {
        "dataset": "THUDM/LongBench",
        "subset": "samsum",
        "metric": "rouge",
        "max_input": 16000,
        "description": "SAMSum dialogue summarization",
    },
    "passage_count": {
        "dataset": "THUDM/LongBench",
        "subset": "passage_count",
        "metric": "count",
        "max_input": 16000,
        "description": "Passage count synthetic",
    },
    "passage_retrieval_en": {
        "dataset": "THUDM/LongBench",
        "subset": "passage_retrieval_en",
        "metric": "acc",
        "max_input": 16000,
        "description": "Passage retrieval English synthetic",
    },
    "lcc": {
        "dataset": "THUDM/LongBench",
        "subset": "lcc",
        "metric": "rouge",
        "max_input": 16000,
        "description": "LCC code completion",
    },
    "repobench_py": {
        "dataset": "THUDM/LongBench",
        "subset": "repobench_py",
        "metric": "rouge",
        "max_input": 16000,
        "description": "RepoBench-P code",
    },
}


def load_longbench_data(tasks: Optional[List[str]] = None, max_examples: Optional[int] = None) -> Dict:
    """Load LongBench data for specified tasks."""
    all_data = {}

    for task_name, config in TASK_CONFIG.items():
        if tasks and task_name not in tasks:
            continue

        print(f"Loading {task_name}...")
        try:
            ds = load_dataset(config["dataset"], config["subset"], trust_remote_code=True)
            split = "test" if "test" in ds else list(ds.keys())[0]
            data = ds[split]

            if max_examples:
                data = data.select(range(min(max_examples, len(data))))

            all_data[task_name] = {
                "data": data,
                "config": config,
            }
        except Exception as e:
            print(f"  Warning: Could not load {task_name}: {e}")

    return all_data


def postprocess_qa(prediction: str, answer: str) -> str:
    """Postprocess QA predictions."""
    prediction = prediction.strip()
    if "Final Answer:" in prediction:
        prediction = prediction.split("Final Answer:")[-1].strip()
    for x in [".", ",", "!", "?", ")", "]", "}"]:
        if prediction.endswith(x):
            prediction = prediction[:-1].strip()
    return prediction


def postprocess_summarization(prediction: str) -> str:
    """Postprocess summarization predictions."""
    return prediction.strip()


def compute_metric(prediction: str, answer: Any, metric: str) -> float:
    """Compute the appropriate metric."""
    if metric == "rouge":
        # Fallback: simple word overlap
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


def compute_scores_from_results(
    task_results: Dict[str, List[Dict]],
    tasks: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute average scores per task from pre-generated results.

    Args:
        task_results: dict of task_name -> list of {prediction, answer, score}
        tasks: list of task names to include

    Returns:
        dict of task_name -> average score
    """
    task_scores = {}
    for task_name, results in task_results.items():
        if tasks and task_name not in tasks:
            continue
        if not results:
            continue

        scores = [r.get("score", 0.0) for r in results]
        avg = sum(scores) / len(scores)
        task_scores[task_name] = avg

    return task_scores


def evaluate_results_file(results_file: str, output_file: str):
    """Load per-task results files and compute overall scores."""
    import glob

    # Find all result files
    pattern = results_file.replace("*", "task_*")
    result_files = glob.glob(f"/home/user/logs/{pattern}")
    if not result_files:
        print(f"No result files found matching {pattern}")
        return

    all_task_scores = {}
    for fpath in result_files:
        fname = os.path.basename(fpath)
        # Extract task name from filename
        task_name = fname.replace("_results.json", "").replace("task_", "").replace("keydiff_", "").replace("baseline_", "")
        with open(fpath) as f:
            results = json.load(f)

        # Support both LongBench format (score) and synthetic format (correct)
        scores = [r.get("score", r.get("correct", 0.0)) for r in results]
        avg = sum(scores) / len(scores) if scores else 0.0
        all_task_scores[task_name] = avg

    # Compute average
    if all_task_scores:
        all_task_scores["average"] = sum(all_task_scores.values()) / len(all_task_scores)

    with open(output_file, "w") as f:
        json.dump(all_task_scores, f, indent=2)

    print(f"Scores written to {output_file}")
    for task, score in sorted(all_task_scores.items()):
        print(f"  {task}: {score:.4f}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate LongBench results")
    parser.add_argument("--load-results", type=str, default="/home/user/logs/task_*_results.json",
                        help="Glob pattern for result files")
    parser.add_argument("--output", type=str, default="/home/user/scoring/scores.json",
                        help="Output file for scores")
    args = parser.parse_args()

    # Load all result files
    import glob
    result_files = glob.glob(args.load_results)

    all_task_scores = {}
    for fpath in result_files:
        fname = os.path.basename(fpath)
        # Extract task name from filename
        task_name = fname.replace("_results.json", "").replace("task_", "").replace("keydiff_", "").replace("baseline_", "")
        with open(fpath) as f:
            results = json.load(f)

        # Support both LongBench format (score) and synthetic format (correct)
        scores = [r.get("score", r.get("correct", 0.0)) for r in results]
        avg = sum(scores) / len(scores) if scores else 0.0
        all_task_scores[task_name] = avg

    # Compute average
    if all_task_scores:
        all_task_scores["average"] = sum(all_task_scores.values()) / len(all_task_scores)

    # Write output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_task_scores, f, indent=2)

    print(f"\nEvaluation results:")
    for task, score in sorted(all_task_scores.items()):
        print(f"  {task}: {score:.4f}")


if __name__ == "__main__":
    main()
