#!/usr/bin/env python3
"""Run the four main conditions and three ablations (or dry-run prompts).

The default backend is ``mock``, which calls no model at all.  A real backend
(``ollama`` / ``openai`` / ``qwen_vl``) must be selected explicitly or via the
config file; even then the runner is resumable, one question at a time.

Usage
-----
    PYTHONPATH=src python3 scripts/run_experiment.py --dry-run --limit 5
    PYTHONPATH=src python3 scripts/run_experiment.py --backend ollama --split val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvspatial.config import load_config, resolve_data_dir, resolve_results_dir  # noqa: E402
from mvspatial.runner import load_questions, run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--questions", default="")
    parser.add_argument("--backend", choices=["mock", "ollama", "openai", "qwen_vl"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--mock-strategy", choices=["oracle", "random", "first", "uncertain"], default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="delete existing predictions for the selected conditions")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg.llm.backend = args.backend
    if args.model:
        cfg.llm.model = args.model
    if args.mock_strategy:
        cfg.llm.mock_strategy = args.mock_strategy
    questions_path = Path(args.questions) if args.questions else resolve_data_dir(cfg) / "questions.jsonl"
    if not questions_path.exists():
        raise SystemExit(f"missing {questions_path}; run scripts/build_benchmark.py first")
    questions = load_questions(questions_path)

    if args.fresh and not args.dry_run:
        pred_dir = resolve_results_dir(cfg) / "predictions"
        for condition in (args.conditions or cfg.run.conditions):
            (pred_dir / f"{condition}.jsonl").unlink(missing_ok=True)

    if cfg.llm.backend == "ollama" and not args.dry_run:
        print(f"[run] calling local Ollama model {cfg.llm.model} on {len(questions)} questions")
    manifest = run(
        questions,
        cfg,
        split=args.split,
        tasks=args.tasks,
        conditions=args.conditions,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(f"[run] backend={manifest['backend']} model={manifest['model']} counts={manifest['counts']}")
    out = "dryrun" if args.dry_run else "predictions"
    print(f"[run] {out} -> {resolve_results_dir(cfg) / out}")


if __name__ == "__main__":
    main()
