"""Official LongBench prompt handling (templates, generation limits, chat-template rule).

Adapted from THUDM/LongBench: config/dataset2prompt.json, config/dataset2maxlen.json and
pred.py (chat template skipped for the few-shot and code-completion tasks; long prompts
truncated in the middle to max_input_tokens before the chat template is applied).
"""

TASK_FILES = {
    "narrativeqa": "narrativeqa.jsonl",
    "multifieldqa_en": "multifieldqa_en.jsonl",
    "hotpotqa": "hotpotqa.jsonl",
    "2wikimqa": "2wikimqa.jsonl",
    "musique": "musique.jsonl",
    "gov_report": "gov_report.jsonl",
    "qmsum": "qmsum.jsonl",
    "trec": "trec.jsonl",
    "triviaqa": "triviaqa.jsonl",
    "samsum": "samsum.jsonl",
    "passage_retrieval_en": "passage_retrieval_en.jsonl",
    "repobench_py": "repobench-p.jsonl",
}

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
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\n"
        "Now, answer the following question based on the above text, only give "
        "me the answer and do not output any other words.\n\nQuestion: {input}\n"
        "Answer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer "
        "and do not output any other words.\n\nThe following are given passages.\n"
        "{context}\n\nAnswer the question based on the given passages. Only give me "
        "the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer "
        "and do not output any other words.\n\nThe following are given passages.\n"
        "{context}\n\nAnswer the question based on the given passages. Only give me "
        "the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "musique": (
        "Answer the question based on the given passages. Only give me the answer "
        "and do not output any other words.\n\nThe following are given passages.\n"
        "{context}\n\nAnswer the question based on the given passages. Only give me "
        "the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary "
        "of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of "
        "the report.\n\nSummary:"
    ),
    "qmsum": (
        "You are given a meeting transcript and a query containing a question or "
        "instruction. Answer the query in one or more sentences.\n\nTranscript:\n"
        "{context}\n\nNow, answer the query based on the above meeting transcript "
        "in one or more sentences.\n\nQuery: {input}\nAnswer:"
    ),
    "trec": (
        "Please determine the type of the question below. Here are some examples "
        "of questions.\n\n{context}\n{input}"
    ),
    "triviaqa": (
        "Answer the question based on the given passage. Only give me the answer "
        "and do not output any other words. The following are some examples.\n\n"
        "{context}\n\n{input}"
    ),
    "samsum": (
        "Summarize the dialogue into a few short sentences. The following are some "
        "examples.\n\n{context}\n\n{input}"
    ),
    "passage_retrieval_en": (
        "Here are 30 paragraphs from Wikipedia, along with an abstract. Please "
        "determine which paragraph the abstract is from.\n\n{context}\n\n"
        "The following is an abstract.\n\n{input}\n\nPlease enter the number of the "
        "paragraph that the abstract is from. The answer format must be like "
        "\"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: "
    ),
    "repobench_py": "Please complete the code given below. \n{context}{input}Next line of code:\n",
}

TASK_MAX_NEW_TOKENS = {
    "narrativeqa": 128,
    "multifieldqa_en": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "gov_report": 512,
    "qmsum": 512,
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
    "passage_retrieval_en": 32,
    "repobench_py": 64,
}

# LongBench pred.py does not wrap these tasks in the chat template.
NO_CHAT_TEMPLATE = {"trec", "triviaqa", "samsum", "repobench_py"}
# The LongBench metric only reads the first line of the prediction for these tasks, so
# generation can stop at the first newline after non-empty text without changing a score.
FIRST_LINE_TASKS = {"trec", "triviaqa", "samsum"}

TASK_CATEGORY = {
    "narrativeqa": "single_doc_qa",
    "multifieldqa_en": "single_doc_qa",
    "hotpotqa": "multi_doc_qa",
    "2wikimqa": "multi_doc_qa",
    "musique": "multi_doc_qa",
    "gov_report": "summarization",
    "qmsum": "summarization",
    "trec": "few_shot",
    "triviaqa": "few_shot",
    "samsum": "few_shot",
    "passage_retrieval_en": "synthetic_retrieval",
    "repobench_py": "code",
}
