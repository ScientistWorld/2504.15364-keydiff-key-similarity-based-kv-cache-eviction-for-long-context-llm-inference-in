"""
LongBench data loader that reads directly from JSONL files.
No datasets library dependency — works offline on compute nodes.

Usage:
    from longbench_loader import load_longbench_task
    data = load_longbench_task("narrativeqa", data_dir="/home/user/data/longbench_raw/data")
"""

import json
import os
from typing import List, Dict, Any


# Mapping from task name to JSONL filename
TASK_FILES = {
    "narrativeqa": "narrativeqa.jsonl",
    "qasper": "qasper.jsonl",
    "multifieldqa_en": "multifieldqa_en.jsonl",
    "hotpotqa": "hotpotqa.jsonl",
    "2wikimqa": "2wikimqa.jsonl",
    "musique": "musique.jsonl",
    "gov_report": "gov_report.jsonl",
    "qmsum": "qmsum.jsonl",
    "multi_news": "multi_news.jsonl",
    "trec": "trec.jsonl",
    "triviaqa": "triviaqa.jsonl",
    "samsum": "samsum.jsonl",
    "passage_count": "passage_count.jsonl",
    "passage_retrieval_en": "passage_retrieval_en.jsonl",
    "lcc": "lcc.jsonl",
    "repobench_py": "repobench-p.jsonl",
}


def load_longbench_task(
    task_name: str,
    data_dir: str = "/home/user/data/longbench_raw/data",
    split: str = "test",
) -> List[Dict[str, Any]]:
    """
    Load a LongBench task from JSONL files.

    Args:
        task_name: Task name (e.g., "narrativeqa", "hotpotqa")
        data_dir: Directory containing the JSONL files
        split: Ignored (all data in single JSONL per task)

    Returns:
        List of examples, each with fields: input, context, answers, length
    """
    if task_name not in TASK_FILES:
        raise ValueError(f"Unknown task: {task_name}. Available: {list(TASK_FILES.keys())}")

    filepath = os.path.join(data_dir, TASK_FILES[task_name])
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"LongBench data not found: {filepath}")

    examples = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    return examples


def get_prompt_and_answer(example: Dict, task_name: str) -> Dict[str, Any]:
    """
    Extract prompt and answer from a LongBench example.

    Returns dict with keys: prompt, context, question, answer
    """
    context = example.get("context", "")
    # The 'input' field contains the question for most tasks
    question = example.get("input", example.get("question", ""))

    # Build prompt based on task type
    if task_name in ["gov_report", "qmsum", "multi_news"]:
        prompt = f"Document: {context}\n\nSummarize:"
    elif task_name in ["lcc", "repobench_py", "repobench-p"]:
        prompt = f"Code: {context}\n\nComplete the code. Expected output:"
    elif task_name == "passage_count":
        prompt = f"Document: {context}\n\nHow many times is the target phrase mentioned? Count:"
    elif task_name == "passage_retrieval_en":
        prompt = f"Context: {context}\n\nQuestion: {question}\n\nWhich paragraph contains the answer? Paragraph:"
    else:
        prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

    answers = example.get("answers", [])
    if isinstance(answers, list) and len(answers) > 0:
        answer = answers[0]
    else:
        answer = str(answers) if answers else ""

    return {
        "prompt": prompt,
        "context": context,
        "question": question,
        "answer": answer,
        "answers": answers if isinstance(answers, list) else [str(answers)],
        "all_classes": example.get("all_classes"),
        "dataset": example.get("dataset", task_name if task_name != "repobench_py" else "repobench-p"),
        "length": example.get("length", 0),
    }
