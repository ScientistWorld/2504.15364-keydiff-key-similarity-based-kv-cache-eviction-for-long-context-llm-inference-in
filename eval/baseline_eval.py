"""Evaluate locally generated baseline prediction files without importing method code."""

import argparse
import json

from update_scores import summarize_method


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="sink", help="Baseline prefix to score from logs/")
    args = parser.parse_args()

    summary = summarize_method(args.prefix)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
