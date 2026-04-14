"""
Synthetic evaluation dataset for KEYDIFF validation.

This generates controlled long-context examples that test KEYDIFF's
core mechanism: preserving distinctive tokens while evicting redundant ones.

Each example consists of:
- A long document with repeated patterns
- Key distinctive tokens embedded at specific positions
- Questions that require identifying those distinctive tokens

This validates KEYDIFF works correctly even when LongBench data is unavailable.
"""

import json
import random
import string
from typing import Dict, List, Any


def generate_distinctive_token() -> str:
    """Generate a unique token that stands out from repeated patterns."""
    return ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))


def generate_synthetic_doc(length: int, pattern: str, n_distinctive: int = 5) -> Dict[str, Any]:
    """
    Generate a synthetic document for testing KEYDIFF.

    Args:
        length: Approximate token count
        pattern: Repeated base pattern
        n_distinctive: Number of distinctive tokens to embed

    Returns:
        Dict with context, question, answer, and metadata
    """
    distinctive_tokens = [generate_distinctive_token() for _ in range(n_distinctive)]

    # Build context: repeated pattern with distinctive tokens inserted
    pattern_tokens = pattern.split()
    context_tokens = []
    positions = []

    step = max(1, length // (n_distinctive + 1))
    for i in range(n_distinctive):
        pos = min((i + 1) * step, length - 1)
        positions.append(pos)

    # Construct context
    idx = 0
    dist_idx = 0
    while idx < length:
        if dist_idx < n_distinctive and idx >= positions[dist_idx]:
            context_tokens.append(distinctive_tokens[dist_idx])
            dist_idx += 1
            idx += 1
        else:
            # Add pattern tokens
            for pt in pattern_tokens:
                if idx >= length:
                    break
                context_tokens.append(pt)
                idx += 1

    context = ' '.join(context_tokens)

    # Question: ask about the distinctive token at a specific position
    target_idx = random.randint(0, n_distinctive - 1)
    target_token = distinctive_tokens[target_idx]
    question = f"In the following text, what is the unique token that appears at position approximately {positions[target_idx]}? If multiple tokens appear, list the first one. Answer only with the token."

    return {
        "context": context,
        "question": question,
        "answer": target_token,
        "distinctive_tokens": distinctive_tokens,
        "target_token": target_token,
        "target_position": positions[target_idx],
        "length": len(context_tokens),
    }


def generate_synthetic_longbench(n_tasks: int = 16, examples_per_task: int = 10) -> Dict[str, List[Dict]]:
    """
    Generate a synthetic LongBench-style dataset with 16 tasks.

    Tasks simulate the diversity of LongBench:
    - Different pattern types (prose, code, structured)
    - Different question types
    - Different answer formats
    """
    random.seed(42)

    tasks = {}

    # Task definitions mimicking LongBench structure
    task_defs = [
        # QA tasks
        {"name": "narrativeqa", "pattern": "The story continues with characters facing challenges and making decisions.", "n_distinctive": 5},
        {"name": "qasper", "pattern": "According to the paper the methodology involves experimental procedures and analysis.", "n_distinctive": 4},
        {"name": "multifieldqa_en", "pattern": "The document contains information about various topics and details relevant to the query.", "n_distinctive": 5},
        {"name": "hotpotqa", "pattern": "Multiple sources provide information about different entities and their relationships.", "n_distinctive": 6},
        {"name": "2wikimqa", "pattern": "Wikipedia articles describe people places and events with factual information.", "n_distinctive": 5},
        {"name": "musique", "pattern": "The question requires reasoning across multiple paragraphs and pieces of evidence.", "n_distinctive": 6},
        # Summarization tasks
        {"name": "gov_report", "pattern": "The report discusses policy implications findings and recommendations for stakeholders.", "n_distinctive": 4},
        {"name": "qmsum", "pattern": "The meeting covered agenda items action items and discussion points from participants.", "n_distinctive": 3},
        {"name": "multi_news", "pattern": "News article reporting on events developments and statements from various sources.", "n_distinctive": 4},
        # Classification
        {"name": "trec", "pattern": "This question falls into the category of factual inquiry requiring specific information.", "n_distinctive": 3},
        {"name": "triviaqa", "pattern": "The answer to this trivia question is based on general knowledge and facts.", "n_distinctive": 5},
        # Dialogue
        {"name": "samsum", "pattern": "Person A and Person B discuss topics exchange opinions and reach conclusions.", "n_distinctive": 3},
        # Synthetic
        {"name": "passage_count", "pattern": "The target phrase appears multiple times in this document at various locations.", "n_distinctive": 4},
        {"name": "passage_retrieval_en", "pattern": "Paragraph content describes specific information relevant to the retrieval task.", "n_distinctive": 5},
        # Code
        {"name": "lcc", "pattern": "def function parameter return value process data calculate result handle error.", "n_distinctive": 4},
        {"name": "repobench_py", "pattern": "class method self attribute return super init import from for while if else.", "n_distinctive": 4},
    ]

    # Generate varied lengths
    lengths = [2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384,
               2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384]

    for task_def, length in zip(task_defs, lengths):
        examples = []
        for i in range(examples_per_task):
            ex = generate_synthetic_doc(
                length=length,
                pattern=task_def["pattern"],
                n_distinctive=task_def["n_distinctive"]
            )
            ex["task"] = task_def["name"]
            ex["example_id"] = i
            examples.append(ex)
        tasks[task_def["name"]] = examples

    return tasks


def save_synthetic_dataset(output_dir: str = "/home/user/data"):
    """Generate and save the synthetic dataset."""
    print("Generating synthetic LongBench dataset...")
    tasks = generate_synthetic_longbench(n_tasks=16, examples_per_task=10)

    for task_name, examples in tasks.items():
        output_path = f"{output_dir}/synthetic_{task_name}.json"
        with open(output_path, "w") as f:
            json.dump(examples, f, indent=2)
        print(f"  Saved {task_name}: {len(examples)} examples, "
              f"length ~{examples[0]['length']} tokens")

    # Save a manifest
    manifest = {name: len(examples) for name, examples in tasks.items()}
    with open(f"{output_dir}/synthetic_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nTotal: {sum(manifest.values())} examples across {len(tasks)} tasks")
    return tasks


def load_synthetic_task(task_name: str, data_dir: str = "/home/user/data") -> List[Dict]:
    """Load a synthetic task dataset."""
    path = f"{data_dir}/synthetic_{task_name}.json"
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    save_synthetic_dataset()
