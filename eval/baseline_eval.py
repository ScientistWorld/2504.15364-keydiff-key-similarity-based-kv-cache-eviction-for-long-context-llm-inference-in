"""
Baseline runner: Sink attention (StreamingLLM) on LongBench.

Saves per-task results to /home/user/logs/task_<name>_results.json
"""

import torch
import json
import os
import sys
from datasets import load_dataset
from tqdm import tqdm
import gc

sys.path.insert(0, "/home/user/method")
from engine import KEYDIFFEngine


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


class SinkEngine(KEYDIFFEngine):
    """Baseline: StreamingLLM/Sink attention. Keeps first 4 tokens + recent."""

    def __init__(self, sink_tokens=4, **kwargs):
        super().__init__(**kwargs)
        self.sink_tokens = sink_tokens

    def _apply_sink_eviction(self, past_key_values):
        """Apply Sink eviction: keep first sink_tokens + recent tokens."""
        evicted_kv = []
        for layer_idx, (k, v) in enumerate(past_key_values):
            seq_len = k.shape[2]
            budget = self.budget

            if seq_len <= budget:
                evicted_kv.append((k, v))
                continue

            sink_len = min(self.sink_tokens, seq_len)
            recent_len = min(budget - sink_len, seq_len - sink_len)

            sink_indices = torch.arange(0, sink_len, device=k.device)
            recent_indices = torch.arange(seq_len - recent_len, seq_len, device=k.device)
            kept_indices = torch.cat([sink_indices, recent_indices]).sort()[0]

            ev_k = torch.index_select(k.squeeze(0), 0, kept_indices).unsqueeze(0)
            ev_v = torch.index_select(v.squeeze(0), 0, kept_indices).unsqueeze(0)
            evicted_kv.append((ev_k, ev_v))

        return tuple(evicted_kv)


def build_prompt(example: Dict, task_name: str) -> str:
    if task_name in ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique"]:
        return f"Context: {example.get('context', '')}\n\nQuestion: {example.get('question', '')}\n\nAnswer:"
    elif task_name in ["gov_report", "qmsum", "multi_news", "samsum"]:
        return f"Document: {example.get('context', '')}\n\nSummarize:"
    elif task_name in ["trec", "triviaqa"]:
        return f"Context: {example.get('context', '')}\n\nQuestion: {example.get('question', '')}\n\nAnswer:"
    elif task_name == "passage_count":
        return f"Document: {example.get('context', '')}\n\nHow many times is the target phrase mentioned? Count:"
    elif task_name == "passage_retrieval_en":
        return f"Context: {example.get('context', '')}\n\nQuestion: {example.get('question', '')}\n\nWhich paragraph contains the answer? Paragraph:"
    elif task_name in ["lcc", "repobench_py"]:
        return f"Code: {example.get('context', '')}\n\nComplete the code. Expected output:"
    return str(example.get("context", "")) + "\n" + str(example.get("question", ""))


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
        ans_text = " ".join(answer) if isinstance(answer, list) else answer
        ans_words = set(ans_text.lower().split())
        return len(pred_words & ans_words) / len(ans_words) if ans_words else 0.0
    elif metric == "f1":
        pred_tokens = prediction.lower().split()
        ans_tokens = " ".join(answer).lower().split() if isinstance(answer, list) else answer.lower().split()
        if not ans_tokens:
            return 0.0
        common = set(pred_tokens) & set(ans_tokens)
        if not common:
            return 0.0
        p = len(common) / len(pred_tokens)
        r = len(common) / len(ans_tokens)
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    elif metric == "acc":
        pred = prediction.strip().lower()
        ans = (answer[0] if isinstance(answer, list) else answer).strip().lower()
        return 1.0 if pred == ans else 0.0
    elif metric == "count":
        import re
        numbers = re.findall(r"\d+", prediction)
        if numbers:
            ans_num = int((answer[0] if isinstance(answer, list) else answer))
            return 1.0 if int(numbers[0]) == ans_num else 0.0
        return 0.0
    return 0.0


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/home/user/shared/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--tasks", type=str, default="narrativeqa,qasper,multifieldqa_en,hotpotqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_prefix", type=str, default="sink")
    args = parser.parse_args()

    tasks = args.tasks.split(",")

    print(f"Sink Attention Baseline Runner")
    print(f"  Model: {args.model}")
    print(f"  Budget: {args.budget}")
    print(f"  Output prefix: {args.output_prefix}")

    engine = SinkEngine(
        model_name=args.model,
        budget=args.budget,
        block_size=args.block_size,
        device=args.device,
        sink_tokens=4,
    )

    os.makedirs("/home/user/logs", exist_ok=True)

    for task_name in tasks:
        if task_name not in TASK_CONFIG:
            continue
        config = TASK_CONFIG[task_name]

        try:
            ds = load_dataset("THUDM/LongBench", config["subset"], trust_remote_code=True)
            split = "test" if "test" in ds else list(ds.keys())[0]
            data = ds[split]
            n = min(args.max_examples or len(data), len(data))

            results = []
            for i in tqdm(range(n), desc=f"sink_{task_name}"):
                example = data[i]
                prompt = build_prompt(example, task_name)
                input_ids = engine.tokenizer(
                    prompt, return_tensors="pt", truncation=True,
                    max_length=min(config.get("max_input", 16000), 16000),
                )["input_ids"].to(engine.device)

                try:
                    generated_ids = engine.generate_blockwise(input_ids, max_new_tokens=args.max_new_tokens)
                    prediction = engine.tokenizer.decode(generated_ids, skip_special_tokens=True)
                except Exception as e:
                    print(f"  Error {i}: {e}")
                    prediction = ""
                    gc.collect()
                    torch.cuda.empty_cache()

                if config["metric"] in ["f1", "acc"]:
                    prediction = postprocess_qa(prediction)

                answer = example.get("answer") or example.get("labels") or ""
                score = compute_metric(prediction, answer, config["metric"])

                results.append({
                    "task": task_name,
                    "example_id": i,
                    "prediction": prediction,
                    "answer": answer if isinstance(answer, str) else str(answer),
                    "score": score,
                })

            out_path = f"/home/user/logs/{args.output_prefix}_task_{task_name}_results.json"
            with open(out_path, "w") as f:
                json.dump(results, f)

            avg = sum(r["score"] for r in results) / len(results)
            print(f"  {task_name}: {avg:.4f}")

        except Exception as e:
            print(f"  Error on {task_name}: {e}")
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
