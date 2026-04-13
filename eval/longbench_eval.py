"""Evaluate local LongBench prediction files using the canonical scorer."""

import argparse
import json

from update_scores import summarize_method


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True, help="Result-file prefix, e.g. keydiff or sink")
    args = parser.parse_args()

    summary = summarize_method(args.prefix)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
