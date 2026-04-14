"""
Official LongBench metric implementations adapted into the local eval package.

These functions mirror the benchmark scoring logic so evaluation can run
offline on compute nodes without depending on the external repository.
"""

import re
import string
from collections import Counter
from difflib import SequenceMatcher

try:
    import jieba
except ImportError:
    jieba = None

try:
    from fuzzywuzzy import fuzz
except ImportError:
    fuzz = None

try:
    from rouge import Rouge
except ImportError:
    Rouge = None


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def normalize_zh_answer(text: str) -> str:
    def white_space_fix(value: str) -> str:
        return "".join(value.split())

    def remove_punc(value: str) -> str:
        cn_punctuation = (
            "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～"
            "｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
        )
        all_punctuation = set(string.punctuation + cn_punctuation)
        return "".join(ch for ch in value if ch not in all_punctuation)

    return white_space_fix(remove_punc(text.lower()))


def count_score(prediction, ground_truth, **kwargs):
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for number in numbers if str(number) == str(ground_truth))
    return 0.0 if len(numbers) == 0 else float(right_num / len(numbers))


def retrieval_score(prediction, ground_truth, **kwargs):
    matches = re.findall(r"Paragraph (\d+)", ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for number in numbers if str(number) == str(ground_truth_id))
    return 0.0 if len(numbers) == 0 else float(right_num / len(numbers))


def retrieval_zh_score(prediction, ground_truth, **kwargs):
    matches = re.findall(r"段落(\d+)", ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for number in numbers if str(number) == str(ground_truth_id))
    return 0.0 if len(numbers) == 0 else float(right_num / len(numbers))


def code_sim_score(prediction, ground_truth, **kwargs):
    all_lines = prediction.lstrip("\n").split("\n")
    candidate = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            candidate = line
            break
    if fuzz is not None:
        return fuzz.ratio(candidate, ground_truth) / 100.0
    return SequenceMatcher(None, candidate, ground_truth).ratio()


def classification_score(prediction, ground_truth, **kwargs):
    all_classes = kwargs["all_classes"]
    em_match_list = [class_name for class_name in all_classes if class_name in prediction]
    filtered = []
    for match_term in em_match_list:
        if match_term in ground_truth and match_term != ground_truth:
            continue
        filtered.append(match_term)
    if ground_truth in filtered:
        return 1.0 / len(filtered)
    return 0.0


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


def rouge_zh_score(prediction, ground_truth, **kwargs):
    prediction = " ".join(_zh_tokens(prediction))
    ground_truth = " ".join(_zh_tokens(ground_truth))
    return rouge_score(prediction, ground_truth)


def f1_score(prediction_tokens, ground_truth_tokens, **kwargs):
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def qa_f1_score(prediction, ground_truth, **kwargs):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    return f1_score(prediction_tokens, ground_truth_tokens)


def qa_f1_zh_score(prediction, ground_truth, **kwargs):
    prediction_tokens = _zh_tokens(prediction)
    ground_truth_tokens = _zh_tokens(ground_truth)
    prediction_tokens = [normalize_zh_answer(token) for token in prediction_tokens]
    ground_truth_tokens = [normalize_zh_answer(token) for token in ground_truth_tokens]
    prediction_tokens = [token for token in prediction_tokens if token]
    ground_truth_tokens = [token for token in ground_truth_tokens if token]
    return f1_score(prediction_tokens, ground_truth_tokens)


def _zh_tokens(text: str):
    if jieba is not None:
        return list(jieba.cut(text, cut_all=False))
    return list(text)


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
    """Score one prediction exactly as LongBench does, returning a 0-1 value."""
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
