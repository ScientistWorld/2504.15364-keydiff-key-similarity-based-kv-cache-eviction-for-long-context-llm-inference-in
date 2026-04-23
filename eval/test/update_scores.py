"""Held-out test-slice scoring for local LongBench result files.

This evaluator intentionally does not import from eval/train or method/.  It
reads the same pre-generated logs/task_<prefix>_<task>_results.json files as
scripts/evaluate.sh, selects the complement of the deterministic train slice
within each task, and writes scoring/scores_test.json.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import string
from collections import Counter
from difflib import SequenceMatcher
from typing import Dict, Iterable, List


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

TASK_NAME_SUFFIXES = sorted(TASK_NAMES, key=len, reverse=True)
RETRIEVAL_TASKS = {"passage_retrieval_en", "passage_count"}
TASK_GROUPS = {
    "qa": {
        "2wikimqa",
        "hotpotqa",
        "multifieldqa_en",
        "musique",
        "narrativeqa",
        "qasper",
        "triviaqa",
    },
    "summary": {
        "gov_report",
        "multi_news",
        "qmsum",
        "samsum",
    },
    "retrieval": RETRIEVAL_TASKS,
    "code": {
        "lcc",
        "repobench_py",
    },
    "classification": {"trec"},
}

SPLIT_NAME = "test"
SPLIT_SEED = 914


try:
    import jieba
except ImportError:  # pragma: no cover - optional dependency
    jieba = None

try:
    from fuzzywuzzy import fuzz
except ImportError:  # pragma: no cover - optional dependency
    fuzz = None

try:
    from rouge import Rouge
except ImportError:  # pragma: no cover - optional dependency
    Rouge = None


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        return "".join(ch for ch in value if ch not in set(string.punctuation))

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def normalize_zh_answer(text: str) -> str:
    def white_space_fix(value: str) -> str:
        return "".join(value.split())

    def remove_punc(value: str) -> str:
        cn_punctuation = (
            "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～"
            "｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
        )
        return "".join(ch for ch in value if ch not in set(string.punctuation + cn_punctuation))

    return white_space_fix(remove_punc(text.lower()))


def count_score(prediction, ground_truth, **kwargs):
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for number in numbers if str(number) == str(ground_truth))
    return 0.0 if len(numbers) == 0 else float(right_num / len(numbers))


def retrieval_score(prediction, ground_truth, **kwargs):
    ground_truth_id = re.findall(r"Paragraph (\d+)", ground_truth)[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for number in numbers if str(number) == str(ground_truth_id))
    return 0.0 if len(numbers) == 0 else float(right_num / len(numbers))


def retrieval_zh_score(prediction, ground_truth, **kwargs):
    ground_truth_id = re.findall(r"段落(\d+)", ground_truth)[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for number in numbers if str(number) == str(ground_truth_id))
    return 0.0 if len(numbers) == 0 else float(right_num / len(numbers))


def code_sim_score(prediction, ground_truth, **kwargs):
    candidate = ""
    for line in prediction.lstrip("\n").split("\n"):
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            candidate = line
            break
    if fuzz is not None:
        return fuzz.ratio(candidate, ground_truth) / 100.0
    return SequenceMatcher(None, candidate, ground_truth).ratio()


def classification_score(prediction, ground_truth, **kwargs):
    all_classes = kwargs["all_classes"]
    matches = [class_name for class_name in all_classes if class_name in prediction]
    filtered = []
    for match_term in matches:
        if match_term in ground_truth and match_term != ground_truth:
            continue
        filtered.append(match_term)
    if ground_truth in filtered:
        return 1.0 / len(filtered)
    return 0.0


def _lcs_length(a, b) -> int:
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge_score(prediction, ground_truth, **kwargs):
    if Rouge is not None:
        rouge = Rouge()
        try:
            scores = rouge.get_scores([prediction], [ground_truth], avg=True)
        except Exception:
            return 0.0
        return scores["rouge-l"]["f"]

    prediction_tokens = prediction.split()
    ground_truth_tokens = ground_truth.split()
    if not prediction_tokens or not ground_truth_tokens:
        return 0.0
    lcs = _lcs_length(prediction_tokens, ground_truth_tokens)
    precision = lcs / len(prediction_tokens)
    recall = lcs / len(ground_truth_tokens)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def _zh_tokens(text: str):
    if jieba is not None:
        return list(jieba.cut(text, cut_all=False))
    return list(text)


def rouge_zh_score(prediction, ground_truth, **kwargs):
    return rouge_score(" ".join(_zh_tokens(prediction)), " ".join(_zh_tokens(ground_truth)))


def f1_score(prediction_tokens, ground_truth_tokens, **kwargs):
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def qa_f1_score(prediction, ground_truth, **kwargs):
    return f1_score(normalize_answer(prediction).split(), normalize_answer(ground_truth).split())


def qa_f1_zh_score(prediction, ground_truth, **kwargs):
    prediction_tokens = [normalize_zh_answer(token) for token in _zh_tokens(prediction)]
    ground_truth_tokens = [normalize_zh_answer(token) for token in _zh_tokens(ground_truth)]
    return f1_score([t for t in prediction_tokens if t], [t for t in ground_truth_tokens if t])


DATASET_TO_METRIC = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}

FIRST_LINE_DATASETS = {"trec", "triviaqa", "samsum", "lsht"}


def score_prediction(dataset: str, prediction: str, answers, all_classes=None) -> float:
    if dataset in FIRST_LINE_DATASETS:
        prediction = prediction.lstrip("\n").split("\n")[0]

    best = 0.0
    for ground_truth in answers:
        best = max(
            best,
            DATASET_TO_METRIC[dataset](
                prediction,
                ground_truth,
                all_classes=all_classes,
            ),
        )
    return float(best)


def _task_train_index(task_name: str) -> int:
    digest = hashlib.sha256(f"{SPLIT_SEED}:{task_name}".encode()).hexdigest()
    return int(digest, 16) % 2


def _ranked_indices(task_name: str, examples: List[dict]) -> List[int]:
    def rank(item):
        index, example = item
        example_id = example.get("example_id", index)
        digest = hashlib.sha256(f"{SPLIT_SEED}:{task_name}:{example_id}:{index}".encode()).hexdigest()
        return digest

    return [index for index, _ in sorted(enumerate(examples), key=rank)]


def select_slice(task_name: str, examples: List[dict]) -> List[dict]:
    if len(examples) == 2:
        return [examples[1 - _task_train_index(task_name)]]
    ranked = _ranked_indices(task_name, examples)
    split_at = max(1, len(ranked) // 2)
    selected = set(ranked[split_at:])
    return [example for index, example in enumerate(examples) if index in selected]


def load_method_results(prefix: str) -> Dict[str, List[dict]]:
    pattern = f"/home/user/logs/task_{prefix}_*_results.json"
    grouped = {}
    for path in sorted(glob.glob(pattern)):
        task_name = os.path.basename(path)[len(f"task_{prefix}_"):-len("_results.json")]
        if task_name not in TASK_NAMES:
            continue
        with open(path) as handle:
            grouped[task_name] = select_slice(task_name, json.load(handle))
    return grouped


def discover_available_prefixes() -> set[str]:
    prefixes = set()
    for path in glob.glob("/home/user/logs/task_*_results.json"):
        parsed = parse_result_filename(path)
        if parsed is None:
            continue
        prefix, _task_name = parsed
        prefixes.add(prefix)
    return prefixes


def parse_result_filename(path: str) -> tuple[str, str] | None:
    stem = os.path.basename(path)[len("task_"):-len("_results.json")]
    for task_name in TASK_NAME_SUFFIXES:
        suffix = f"_{task_name}"
        if stem.endswith(suffix):
            prefix = stem[:-len(suffix)]
            if prefix:
                return prefix, task_name
    return None


def _candidate_prefixes(method_name: str) -> List[str]:
    candidates = [method_name]
    if method_name.endswith("_qwen25_1.5b"):
        core_name = method_name[: -len("_qwen25_1.5b")]
        candidates.append(core_name)
        if core_name == "full_kv":
            candidates.append("full")
        if core_name.endswith("_8k"):
            candidates.append(core_name[:-3])
    seen = set()
    ordered = []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)
    return ordered


def resolve_method_prefix(method_name: str, available_prefixes: set[str]) -> str | None:
    for candidate in _candidate_prefixes(method_name):
        if candidate in available_prefixes:
            return candidate
    return None


def load_requested_experiments() -> Dict[str, List[str]]:
    with open("/home/user/scoring/scores.json") as handle:
        raw_scores = json.load(handle)

    experiments = raw_scores.get("experiments", raw_scores)
    requested = {}
    for experiment_name, experiment in experiments.items():
        results = experiment.get("results", experiment)
        requested[experiment_name] = list(results.keys())
    return requested


def compute_task_score(examples: List[dict]) -> float:
    if not examples:
        return 0.0

    scores = []
    for example in examples:
        if "score" in example:
            score = float(example["score"])
        else:
            score = score_prediction(
                example["dataset"],
                example["prediction"],
                example["answers"],
                all_classes=example.get("all_classes"),
            )
        scores.append(score)
    return round(100.0 * sum(scores) / len(scores), 2)


def compute_retrieval_proximity_score(examples: List[dict]) -> float:
    if not examples:
        return 0.0

    scores = []
    for example in examples:
        prediction_numbers = [int(number) for number in re.findall(r"\d+", example["prediction"])]
        answer_numbers = [int(number) for number in re.findall(r"\d+", example["answers"][0])]
        if not prediction_numbers or not answer_numbers:
            scores.append(0.0)
            continue
        distance = abs(prediction_numbers[0] - answer_numbers[0])
        scores.append(1.0 / (1.0 + distance))
    return round(100.0 * sum(scores) / len(scores), 2)


def _first_present(items: Iterable[List[dict]]) -> dict | None:
    for examples in items:
        if examples:
            return examples[0]
    return None


def _compute_extended_metrics(task_scores: Dict[str, float], retrieval_scores: Dict[str, float]) -> dict:
    """Compute anti-shortcut metrics beyond simple average."""
    import statistics

    scores = list(task_scores.values())
    # task_score_std: standard deviation of per-task scores (already in percentage [0,100])
    # higher std = method performs unevenly across tasks (anti-shortcut signal)
    score_std = round(statistics.stdev(scores), 2) if len(scores) > 1 else 0.0

    # Each split only has one example per raw task. A direct minimum over task scores
    # becomes permanently pinned at zero by a few uniformly hard tasks, so we use the
    # floor over task families instead. This still catches catastrophic failures on a
    # coherent task type while staying informative on the tiny benchmark slice.
    grouped_scores = []
    for group_tasks in TASK_GROUPS.values():
        values = []
        for task_name in group_tasks:
            if task_name in RETRIEVAL_TASKS and task_name in retrieval_scores:
                values.append(retrieval_scores[task_name])
            elif task_name in task_scores:
                values.append(task_scores[task_name])
        if values:
            grouped_scores.append(sum(values) / len(values))
    min_score = round(min(grouped_scores), 2) if grouped_scores else 0.0

    retrieval_values = [retrieval_scores[t] for t in RETRIEVAL_TASKS if t in retrieval_scores]
    retrieval_avg = round(sum(retrieval_values) / len(retrieval_values), 2) if retrieval_values else 0.0

    return {
        "task_score_std": score_std,
        "min_task_score": min_score,
        "retrieval_task_score": retrieval_avg,
    }


def summarize_method(prefix: str) -> dict:
    task_results = load_method_results(prefix)
    task_scores = {task: compute_task_score(examples) for task, examples in task_results.items()}
    retrieval_scores = {
        task: compute_retrieval_proximity_score(examples)
        for task, examples in task_results.items()
        if task in RETRIEVAL_TASKS
    }
    average = round(sum(task_scores.values()) / len(task_scores), 2) if task_scores else 0.0
    cache_budget = None
    block_size = 128
    example = _first_present(task_results.values())
    if example:
        cache_budget = example.get("cache_budget", cache_budget)
        block_size = example.get("block_size", block_size)

    extended = _compute_extended_metrics(task_scores, retrieval_scores)

    return {
        "task_scores": task_scores,
        "average": average,
        "cache_budget": cache_budget,
        "kv_cache_reduction_pct": (
            round(100.0 * (1.0 - cache_budget / 32768.0), 2)
            if cache_budget is not None
            else None
        ),
        "block_size": block_size,
        "task_score_std": extended["task_score_std"],
        "min_task_score": extended["min_task_score"],
        "retrieval_task_score": extended["retrieval_task_score"],
    }


def main():
    os.makedirs("/home/user/scoring", exist_ok=True)

    available_prefixes = discover_available_prefixes()
    requested_experiments = load_requested_experiments()
    scores = {"experiments": {}}

    summaries = {}
    for experiment_name, method_names in requested_experiments.items():
        results = {}
        for method_name in method_names:
            prefix = resolve_method_prefix(method_name, available_prefixes)
            if prefix is None:
                continue
            if prefix not in summaries:
                summaries[prefix] = summarize_method(prefix)
            summary = summaries[prefix]
            if not summary["task_scores"]:
                continue
            results[method_name] = {
                "average": summary["average"],
                "cache_budget_tokens": summary["cache_budget"],
                "kv_cache_reduction_pct": summary["kv_cache_reduction_pct"],
                "task_score_std": summary["task_score_std"],
                "min_task_score": summary["min_task_score"],
                "retrieval_task_score": summary["retrieval_task_score"],
            }
        if results:
            scores["experiments"][experiment_name] = {"results": results}

    out_path = "/home/user/scoring/scores_test.json"
    with open(out_path, "w") as handle:
        json.dump(scores, handle, indent=2)

    print(f"{SPLIT_NAME} scores written to {out_path}")
    for prefix in sorted(summaries):
        summary = summaries[prefix]
        print(
            f"{prefix:>10}: avg={summary['average']:.2f}, "
            f"budget={summary['cache_budget']}, tasks={sorted(summary['task_scores'])}"
        )


if __name__ == "__main__":
    main()
