"""Official LongBench metrics (THUDM/LongBench metrics.py / eval.py), stdlib fallbacks.

`rouge` and `fuzzywuzzy` are not installed in the container: ROUGE-L falls back to a
whitespace-token LCS F-measure and code similarity to difflib's ratio (what fuzzywuzzy
uses without python-Levenshtein). Scores are in [0, 1].
"""

import re
import string
from collections import Counter
from difflib import SequenceMatcher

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
