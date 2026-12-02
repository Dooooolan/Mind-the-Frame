#!/usr/bin/env python3
"""Recompute every gold answer from raw ScanNet data + audit prompts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvspatial.config import load_config, resolve_data_dir, resolve_results_dir  # noqa: E402
from mvspatial.runner import load_questions  # noqa: E402
from mvspatial.verify import verify_all, write_verification  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--questions", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    cfg = load_config(args.config)
    qpath = Path(args.questions) if args.questions else resolve_data_dir(cfg) / "questions.jsonl"
    questions = load_questions(qpath)
    result = verify_all(questions, cfg)
    out = Path(args.out) if args.out else resolve_results_dir(cfg) / "verification"
    write_verification(result, out)
    print(result["summary"])


if __name__ == "__main__":
    main()
