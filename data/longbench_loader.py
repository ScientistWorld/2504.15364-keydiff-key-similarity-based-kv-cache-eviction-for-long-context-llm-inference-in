"""
LongBench data loader that reads directly from JSONL files.
No datasets library dependency — works offline on compute nodes.

Usage:
    from longbench_loader import load_longbench_task
    data = load_longbench_task("narrativeqa", data_dir="/home/user/data/downloads/longbench/data")
"""

import json
import os
from typing import List, Dict, Any


DEFAULT_LONGBENCH_DATA_DIR = "/home/user/data/downloads/longbench/data"
LEGACY_LONGBENCH_DATA_DIR = "/home/user/data/longbench_raw/data"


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


# Official LongBench prompt templates adapted from:
# https://raw.githubusercontent.com/THUDM/LongBench/main/LongBench/config/dataset2prompt.json
TASK_PROMPTS = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, "
        "and a question. Answer the question as concisely as you can, using a "
        "single phrase if possible. Do not provide any explanation.\n\n"
        "Story: {context}\n\n"
        "Now, answer the question based on the story as concisely as you can, "
        "using a single phrase if possible. Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question "
        "as concisely as you can, using a single phrase or sentence if possible. "
        "If the question cannot be answered based on the information in the "
        "article, write \"unanswerable\". If the question is a yes/no question, "
        "answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
        "Article: {context}\n\n"
        "Answer the question based on the above article as concisely as you can, "
        "using a single phrase or sentence if possible. If the question cannot "
        "be answered based on the information in the article, write "
        "\"unanswerable\". If the question is a yes/no question, answer \"yes\", "
        "\"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\n"
        "Now, answer the following question based on the above text, only give "
        "me the answer and do not output any other words.\n\nQuestion: {input}\n"
        "Answer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer "
        "and do not output any other words.\n\nThe following are given passages.\n"
        "{context}\n\nQuestion: {input}\nAnswer:"
    ),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer "
        "and do not output any other words.\n\nThe following are given passages.\n"
        "{context}\n\nQuestion: {input}\nAnswer:"
    ),
    "musique": (
        "Answer the question based on the given passages. Only give me the answer "
        "and do not output any other words.\n\nThe following are given passages.\n"
        "{context}\n\nQuestion: {input}\nAnswer:"
    ),
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary "
        "of the report.\n\nReport:\n{context}\n\nSummary:"
    ),
    "qmsum": (
        "You are given a meeting transcript and a query containing a question or "
        "instruction. Answer the query in one or more sentences.\n\nTranscript:\n"
        "{context}\n\nQuery: {input}\nAnswer:"
    ),
    "multi_news": (
        "You are given several news passages. Write a one-page summary of all "
        "news. \n\nNews:\n{context}\n\nSummary:"
    ),
    "trec": (
        "Please determine the type of the question below. Here are some examples "
        "of questions.\n\n{context}\n{input}"
    ),
    "triviaqa": (
        "Answer the question based on the given passage. Only give me the answer "
        "and do not output any other words.\n\nThe following are given passages.\n"
        "{context}\n\nQuestion: {input}\nAnswer:"
    ),
    "samsum": (
        "Summarize the following dialogue.\n\n{context}\n\nSummary:"
    ),
    "passage_count": (
        "There are some paragraphs below sourced from Wikipedia. Some of them may "
        "be duplicates. Please carefully read these paragraphs and determine how "
        "many unique paragraphs there are after removing duplicates. In other "
        "words, please determine the number of distinct paragraphs in the input. \n\n"
        "{context}\n\nPlease enter the final number of distinct paragraphs after "
        "removing duplicates. The answer should be a single number, not a "
        "sentence.\n\nAnswer:"
    ),
    "passage_retrieval_en": (
        "Here are 30 paragraphs from Wikipedia, along with an abstract. Please "
        "determine which paragraph the abstract is from.\n\n{context}\n\n"
        "{input}\n\nThe answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\n"
        "Answer:"
    ),
    "lcc": (
        "Please complete the code given below. \n{context}"
    ),
    "repobench_py": (
        "Please complete the code given below. \n{context}"
    ),
}


# Official LongBench generation limits adapted from:
# https://raw.githubusercontent.com/THUDM/LongBench/main/LongBench/config/dataset2maxlen.json
TASK_MAX_NEW_TOKENS = {
    "narrativeqa": 128,
    "qasper": 128,
    "multifieldqa_en": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "gov_report": 512,
    "qmsum": 512,
    "multi_news": 512,
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
    "passage_count": 32,
    "passage_retrieval_en": 32,
    "lcc": 64,
    "repobench_py": 64,
}


def load_longbench_task(
    task_name: str,
    data_dir: str = DEFAULT_LONGBENCH_DATA_DIR,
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
        legacy_path = os.path.join(LEGACY_LONGBENCH_DATA_DIR, TASK_FILES[task_name])
        if data_dir == DEFAULT_LONGBENCH_DATA_DIR and os.path.exists(legacy_path):
            filepath = legacy_path
        else:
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

    prompt_template = TASK_PROMPTS.get(task_name)
    if prompt_template is None:
        prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    else:
        prompt = prompt_template.format(context=context, input=question)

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
        "max_new_tokens": TASK_MAX_NEW_TOKENS.get(task_name, 128),
    }
