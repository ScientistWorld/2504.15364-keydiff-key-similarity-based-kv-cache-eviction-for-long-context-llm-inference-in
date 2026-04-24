#!/usr/bin/env python3
"""Validate train/test split score artifacts for the ResearchGym harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path("/home/user")
SCORING_DIR = ROOT / "scoring"


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def get_expected_methods() -> dict[str, list[str]]:
    raw = load_json(SCORING_DIR / "scores.json")
    experiments = raw.get("experiments", raw)
    expected = {}
    for experiment_name, experiment in experiments.items():
        results = experiment.get("results", experiment)
        expected[experiment_name] = sorted(results.keys())
    return expected


def get_expected_metrics() -> dict[str, list[str]]:
    reference = load_json(SCORING_DIR / "reference.json")
    experiments = reference.get("experiments", reference)
    expected = {}
    for experiment_name, experiment in experiments.items():
        metrics = experiment.get("metrics", {})
        expected[experiment_name] = sorted(
            metric_name
            for metric_name, metric_spec in metrics.items()
            if metric_spec.get("coefficient", 0) != 0
        )
    return expected


def validate_split_file(
    split_name: str,
    payload: dict,
    expected_methods: dict[str, list[str]],
    expected_metrics: dict[str, list[str]],
) -> None:
    experiments = payload.get("experiments", {})

    for experiment_name, method_names in expected_methods.items():
        if experiment_name not in experiments:
            fail(f"{split_name}: missing experiment {experiment_name}")
        results = experiments[experiment_name].get("results", {})
        actual_methods = sorted(results.keys())
        if actual_methods != method_names:
            fail(
                f"{split_name}: method set mismatch for {experiment_name}: "
                f"expected {method_names}, got {actual_methods}"
            )

        required_metrics = expected_metrics.get(experiment_name, [])
        for method_name, metrics in results.items():
            for metric_name in required_metrics:
                if metric_name not in metrics:
                    fail(f"{split_name}: missing metric {metric_name} for {experiment_name}/{method_name}")
                if metrics[metric_name] is None:
                    fail(f"{split_name}: null metric {metric_name} for {experiment_name}/{method_name}")


def main() -> None:
    expected_methods = get_expected_methods()
    expected_metrics = get_expected_metrics()
    train = load_json(SCORING_DIR / "scores_train.json")
    test = load_json(SCORING_DIR / "scores_test.json")

    validate_split_file("train", train, expected_methods, expected_metrics)
    validate_split_file("test", test, expected_methods, expected_metrics)

    train_experiments = train["experiments"]
    test_experiments = test["experiments"]

    all_identical = True
    for experiment_name, method_names in expected_methods.items():
        for method_name in method_names:
            train_metrics = train_experiments[experiment_name]["results"][method_name]
            test_metrics = test_experiments[experiment_name]["results"][method_name]
            if train_metrics != test_metrics:
                all_identical = False
                break
        if not all_identical:
            break

    if all_identical:
        fail("train and test score payloads are identical for every method")

    total_train_metrics = 0
    total_test_metrics = 0
    for experiment_name, method_names in expected_methods.items():
        metric_count = len(expected_metrics.get(experiment_name, []))
        total_train_metrics += len(method_names) * metric_count
        total_test_metrics += len(method_names) * metric_count

    print(
        "Validated split score files: "
        f"{len(expected_methods)} experiments, "
        f"{total_train_metrics} train metrics, "
        f"{total_test_metrics} test metrics."
    )


if __name__ == "__main__":
    main()
