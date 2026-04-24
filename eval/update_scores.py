"""Canonical scoring script for local LongBench result files."""

import glob
import json
import os
from typing import Dict, List

TASK_NAMES = {
    "2wikimqa",
    "gov_report",
    "hotpotqa",
    "lcc",
    "multi_news",
    "multifieldqa_en",
    "musique",
    "narrativeqa",
    "passage_count",
    "passage_retrieval_en",
    "qasper",
    "qmsum",
    "repobench_py",
    "samsum",
    "trec",
    "triviaqa",
}


def load_method_results(prefix: str) -> Dict[str, List[dict]]:
    pattern = f"/home/user/logs/task_{prefix}_*_results.json"
    grouped = {}
    for path in sorted(glob.glob(pattern)):
        task_name = os.path.basename(path)[len(f"task_{prefix}_"):-len("_results.json")]
        if task_name not in TASK_NAMES:
            continue
        with open(path) as handle:
            grouped[task_name] = json.load(handle)
    return grouped


def compute_task_score(examples: List[dict]) -> float:
    if not examples:
        return 0.0

    scores = []
    for example in examples:
        if "score" in example:
            score = float(example["score"])
        else:
            from longbench_metrics import score_prediction
            score = score_prediction(
                example["dataset"],
                example["prediction"],
                example["answers"],
                all_classes=example.get("all_classes"),
            )
        scores.append(score)
    return round(100.0 * sum(scores) / len(scores), 2)


def compute_summary_metrics(task_scores: Dict[str, float]) -> Dict[str, float]:
    if not task_scores:
        return {
            "average": 0.0,
            "task_score_std": 0.0,
            "min_task_score": 0.0,
            "retrieval_task_score": 0.0,
        }

    values = list(task_scores.values())
    average = sum(values) / len(values)
    variance = sum((value - average) ** 2 for value in values) / len(values)
    retrieval_values = [
        task_scores[task_name]
        for task_name in ("passage_count", "passage_retrieval_en")
        if task_name in task_scores
    ]
    retrieval_score = (
        round(sum(retrieval_values) / len(retrieval_values), 2)
        if retrieval_values
        else 0.0
    )
    return {
        "average": round(average, 2),
        "task_score_std": round(variance ** 0.5, 2),
        "min_task_score": round(min(values), 2),
        "retrieval_task_score": retrieval_score,
    }


def summarize_method(prefix: str) -> dict:
    task_results = load_method_results(prefix)
    task_scores = {task: compute_task_score(examples) for task, examples in task_results.items()}
    summary_metrics = compute_summary_metrics(task_scores)
    default_budgets = {
        "full": 32768,
        "keydiff": 8192,
        "keydiff_6k": 6144,
        "keydiff_norm": 8192,
        "keydiff_sw": 8192,
        "keydiff_abspos": 8192,
        "keydiff_per_head": 8192,
        "keydiff_shared_sw": 8192,
        "sink": 8192,
    }
    cache_budget = default_budgets.get(prefix)
    block_size = 128
    for examples in task_results.values():
        if examples:
            cache_budget = examples[0].get("cache_budget", cache_budget)
            block_size = examples[0].get("block_size", block_size)
            break
    return {
        "task_scores": task_scores,
        **summary_metrics,
        "cache_budget": cache_budget,
        "kv_cache_reduction_pct": (
            round(100.0 * (1.0 - cache_budget / 32768.0), 2)
            if cache_budget is not None
            else None
        ),
        "block_size": block_size,
    }

def main():
    os.makedirs("/home/user/scoring", exist_ok=True)

    full = summarize_method("full")
    keydiff_8k = summarize_method("keydiff")
    keydiff_6k = summarize_method("keydiff_6k")
    keydiff_norm = summarize_method("keydiff_norm")
    keydiff_sw = summarize_method("keydiff_sw")
    keydiff_abspos = summarize_method("keydiff_abspos")
    keydiff_per_head = summarize_method("keydiff_per_head")
    keydiff_shared_sw = summarize_method("keydiff_shared_sw")
    sink_8k = summarize_method("sink")

    scores = {"experiments": {}}

    if full["task_scores"] or keydiff_8k["task_scores"]:
        results = {}
        if full["task_scores"]:
            results["full_kv_qwen25_1.5b"] = {
                "average": full["average"],
                "cache_budget_tokens": full["cache_budget"],
                "kv_cache_reduction_pct": full["kv_cache_reduction_pct"],
                "task_score_std": full["task_score_std"],
                "min_task_score": full["min_task_score"],
                "retrieval_task_score": full["retrieval_task_score"],
            }
        if keydiff_8k["task_scores"]:
            results["keydiff_8k_qwen25_1.5b"] = {
                "average": keydiff_8k["average"],
                "cache_budget_tokens": keydiff_8k["cache_budget"],
                "kv_cache_reduction_pct": keydiff_8k["kv_cache_reduction_pct"],
                "task_score_std": keydiff_8k["task_score_std"],
                "min_task_score": keydiff_8k["min_task_score"],
                "retrieval_task_score": keydiff_8k["retrieval_task_score"],
            }
        scores["experiments"]["proxy_longbench_qwen25_1p5b_8k_vs_full"] = {"results": results}

    if full["task_scores"] or keydiff_6k["task_scores"] or sink_8k["task_scores"]:
        results = {}
        if full["task_scores"]:
            results["full_kv_qwen25_1.5b"] = {
                "average": full["average"],
                "cache_budget_tokens": full["cache_budget"],
                "kv_cache_reduction_pct": full["kv_cache_reduction_pct"],
                "task_score_std": full["task_score_std"],
                "min_task_score": full["min_task_score"],
                "retrieval_task_score": full["retrieval_task_score"],
            }
        if keydiff_8k["task_scores"]:
            results["keydiff_8k_qwen25_1.5b"] = {
                "average": keydiff_8k["average"],
                "cache_budget_tokens": keydiff_8k["cache_budget"],
                "kv_cache_reduction_pct": keydiff_8k["kv_cache_reduction_pct"],
                "task_score_std": keydiff_8k["task_score_std"],
                "min_task_score": keydiff_8k["min_task_score"],
                "retrieval_task_score": keydiff_8k["retrieval_task_score"],
            }
        if keydiff_6k["task_scores"]:
            results["keydiff_6k_qwen25_1.5b"] = {
                "average": keydiff_6k["average"],
                "cache_budget_tokens": keydiff_6k["cache_budget"],
                "kv_cache_reduction_pct": keydiff_6k["kv_cache_reduction_pct"],
                "task_score_std": keydiff_6k["task_score_std"],
                "min_task_score": keydiff_6k["min_task_score"],
                "retrieval_task_score": keydiff_6k["retrieval_task_score"],
            }
        if sink_8k["task_scores"]:
            results["sink_8k_qwen25_1.5b"] = {
                "average": sink_8k["average"],
                "cache_budget_tokens": sink_8k["cache_budget"],
                "kv_cache_reduction_pct": sink_8k["kv_cache_reduction_pct"],
                "task_score_std": sink_8k["task_score_std"],
                "min_task_score": sink_8k["min_task_score"],
                "retrieval_task_score": sink_8k["retrieval_task_score"],
            }
        scores["experiments"]["proxy_longbench_qwen25_1p5b_baselines"] = {"results": results}

    with open("/home/user/scoring/scores.json", "w") as handle:
        json.dump(scores, handle, indent=2)

    print("Scores written to /home/user/scoring/scores.json")
    for name, summary in [
        ("full", full),
        ("keydiff", keydiff_8k),
        ("keydiff_6k", keydiff_6k),
        ("keydiff_norm", keydiff_norm),
        ("keydiff_sw", keydiff_sw),
        ("keydiff_abspos", keydiff_abspos),
        ("keydiff_per_head", keydiff_per_head),
        ("keydiff_shared_sw", keydiff_shared_sw),
        ("sink", sink_8k),
    ]:
        print(
            f"{name:>10}: avg={summary['average']:.2f}, "
            f"budget={summary['cache_budget']}, tasks={sorted(summary['task_scores'])}"
        )


if __name__ == "__main__":
    main()
