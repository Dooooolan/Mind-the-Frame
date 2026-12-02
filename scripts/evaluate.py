#!/usr/bin/env python3
"""Aggregate predictions into the report tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvspatial.config import load_config, resolve_data_dir, resolve_results_dir  # noqa: E402
from mvspatial.evaluate import aggregate, write_outputs  # noqa: E402
from mvspatial.runner import load_questions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--questions", default="")
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--backend", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    qpath = Path(args.questions) if args.questions else resolve_data_dir(cfg) / "questions.jsonl"
    questions = load_questions(qpath)
    conditions = args.conditions or cfg.run.conditions
    result = aggregate(
        questions,
        resolve_results_dir(cfg) / "predictions",
        conditions,
        backend=args.backend or cfg.llm.backend,
    )
    write_outputs(result, resolve_results_dir(cfg) / "metrics")
    print((resolve_results_dir(cfg) / "metrics" / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
