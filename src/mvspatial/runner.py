"""Experiment runner: prompts -> backend -> incremental JSONL.

Every prediction row stores the exact prompt, the raw response, the model id,
the condition and the gold letter, so a reviewer can recompute every number
without re-running the model.

The runner is deliberately resumable (one JSONL per condition).  With the
default ``mock`` backend it never touches a GPU.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

from .config import Config, resolve_data_dir, resolve_results_dir
from .llm import LLMBackend, build_backend, parse_choice
from .prompts import build_prompt

ABSTAIN_MARKERS = ("cannot be determined", "uncertain", "unknown", "cannot tell")


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def _config_hash(cfg: Config) -> str:
    payload = json.dumps(cfg.to_dict(), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


def filter_questions(
    questions: Iterable[dict[str, Any]],
    cfg: Config,
    split: str | None = None,
    tasks: list[str] | None = None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    split = split or cfg.run.split
    tasks = tasks or cfg.run.tasks
    out = []
    for q in questions:
        if split != "all" and q.get("split") != split:
            continue
        if tasks and q.get("task") not in tasks:
            continue
        out.append(q)
    if limit and limit > 0:
        out = out[:limit]
    return out


def _existing_keys(path: Path) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    if not path.exists():
        return keys
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
                keys.add((str(row.get("qid")), str(row.get("condition"))))
            except Exception:
                continue
    return keys


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(
    questions: list[dict[str, Any]],
    cfg: Config,
    backend: LLMBackend | None = None,
    *,
    split: str | None = None,
    tasks: list[str] | None = None,
    conditions: list[str] | None = None,
    limit: int = 0,
    dry_run: bool = False,
) -> dict[str, Any]:
    backend = backend or build_backend(cfg)
    conditions = conditions or cfg.run.conditions
    split = split or cfg.run.split
    results_dir = resolve_results_dir(cfg)
    # Dry-run prompts never share the real prediction files, otherwise a later
    # real run would resume past them and silently skip every question.
    pred_dir = results_dir / ("dryrun" if dry_run else "predictions")
    selected = filter_questions(questions, cfg, split=split, tasks=tasks, limit=limit)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "backend": backend.name,
        "model": cfg.llm.model,
        "supports_vision": backend.supports_vision,
        "conditions": conditions,
        "split": split,
        "tasks": tasks or cfg.run.tasks,
        "n_questions": len(selected),
        "config_hash": _config_hash(cfg),
        "git_commit": _git_commit(),
        "config": cfg.to_dict(),
        "dry_run": dry_run,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"run_manifest_{backend.name}.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    counts: dict[str, dict[str, int]] = {}
    for condition in conditions:
        path = pred_dir / f"{condition}.jsonl"
        done = _existing_keys(path) if cfg.run.resume else set()
        n_done = 0
        n_new = 0
        for q in selected:
            key = (q["qid"], condition)
            if key in done:
                n_done += 1
                continue
            prompt = build_prompt(q, condition, cfg)
            row: dict[str, Any] = {
                "qid": q["qid"],
                "scene_id": q.get("scene_id"),
                "task": q.get("task"),
                "split": q.get("split"),
                "condition": condition,
                "gold_answer": q.get("answer"),
                "gold_semantic": q.get("answer_semantic"),
                "options": q.get("options"),
                "prompt": {"system": prompt.system, "user": prompt.user, "images": prompt.images},
                "evidence": prompt.evidence,
            }
            if dry_run:
                row["response"] = {"text": "", "meta": {"dry_run": True}}
                row["prediction"] = {"answer": None, "correct": None, "abstained": None, "invalid": None}
            else:
                try:
                    images = [
                        str(p) if Path(p).is_absolute() else str(resolve_data_dir(cfg) / p)
                        for p in prompt.images
                    ]
                    response = backend.generate(
                        prompt.system,
                        prompt.user,
                        images,
                        meta={
                            "qid": q["qid"],
                            "answer": q.get("answer"),
                            "options": q.get("options", {}),
                            "task": q.get("task"),
                            "condition": condition,
                        },
                    )
                    answer = parse_choice(response.text, q.get("options", {}))
                    chosen_text = q.get("options", {}).get(answer, "") if answer else ""
                    abstained = any(m in chosen_text.lower() for m in ABSTAIN_MARKERS)
                    row["response"] = {"text": response.text, "meta": response.meta}
                    row["prediction"] = {
                        "answer": answer,
                        "correct": bool(answer is not None and answer == q.get("answer")),
                        "abstained": bool(abstained),
                        "invalid": answer is None,
                    }
                except Exception as exc:  # keep going; one bad call must not kill the run
                    row["response"] = {"text": "", "meta": {"error": repr(exc)}}
                    row["prediction"] = {"answer": None, "correct": False, "abstained": False, "invalid": True}
            _append(path, row)
            n_new += 1
        counts[condition] = {"already_done": n_done, "new": n_new, "total": n_new + n_done}
    manifest["counts"] = counts
    return manifest


def run_cli(args: Any) -> dict[str, Any]:
    from .config import load_config

    cfg = load_config(args.config)
    if args.backend:
        cfg.llm.backend = args.backend
    questions = load_questions(args.questions)
    return run(
        questions,
        cfg,
        split=args.split,
        tasks=args.tasks,
        conditions=args.conditions,
        limit=args.limit,
        dry_run=args.dry_run,
    )
