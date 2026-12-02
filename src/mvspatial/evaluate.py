"""Metrics, confidence intervals and paired significance tests.

Every table reports n, accuracy, abstention rate and selective accuracy.
Abstention is never silently rewarded: the main accuracy counts an abstention
as wrong, and the selective accuracy is reported next to coverage.

``verify.py`` is separate and recomputes ground truth from raw ScanNet
annotations; this module only aggregates the saved predictions.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import resolve_results_dir
from .llm import extract_json
from .runner import load_questions

ABSTAIN_MARKERS = ("cannot be determined", "uncertain", "unknown", "cannot tell")


def _confidence(text: str) -> float | None:
    parsed = extract_json(text or "")
    if not parsed:
        return None
    value = parsed.get("confidence")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_predictions(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _acc(rows: list[dict[str, Any]], key: str = "correct") -> float:
    return float(np.mean([1.0 if r.get("prediction", {}).get(key) else 0.0 for r in rows])) if rows else float("nan")


def _bootstrap_ci(flags: list[int], n_boot: int = 2000, seed: int = 4207) -> tuple[float, float]:
    if not flags:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    arr = np.asarray(flags, dtype=np.float32)
    means = np.empty(n_boot, dtype=np.float32)
    n = len(arr)
    for i in range(n_boot):
        means[i] = arr[rng.randint(0, n, n)].mean()
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial with p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0**n)
    return float(min(1.0, 2.0 * tail))


def aggregate(
    questions: list[dict[str, Any]],
    pred_dir: Path,
    conditions: Iterable[str],
    backend: str = "",
) -> dict[str, Any]:
    by_qid = {q["qid"]: q for q in questions}
    table: list[dict[str, Any]] = []
    per_condition_rows: dict[str, list[dict[str, Any]]] = {}
    for condition in conditions:
        rows = load_predictions(pred_dir / f"{condition}.jsonl")
        rows = [r for r in rows if r.get("qid") in by_qid]
        per_condition_rows[condition] = rows
        for task in ["ALL", "frame_shift", "occlusion", "affordance"]:
            subset = rows if task == "ALL" else [r for r in rows if r.get("task") == task]
            flags = [1 if r.get("prediction", {}).get("correct") else 0 for r in subset]
            abst = [1 if r.get("prediction", {}).get("abstained") else 0 for r in subset]
            invalid = [1 if r.get("prediction", {}).get("invalid") else 0 for r in subset]
            non_abst = [r for r in subset if not r.get("prediction", {}).get("abstained")]
            lo, hi = _bootstrap_ci(flags)
            conf = [
                _confidence(r.get("response", {}).get("text", ""))
                for r in subset
            ]
            conf = [c for c in conf if c is not None]
            table.append(
                {
                    "condition": condition,
                    "task": task,
                    "n": len(subset),
                    "accuracy": round(float(np.mean(flags)), 4) if flags else None,
                    "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4),
                    "abstention_rate": round(float(np.mean(abst)), 4) if abst else None,
                    "selective_accuracy": round(_acc(non_abst), 4) if non_abst else None,
                    "coverage": round(len(non_abst) / len(subset), 4) if subset else None,
                    "invalid_rate": round(float(np.mean(invalid)), 4) if invalid else None,
                    "mean_confidence": round(float(np.mean(conf)), 3) if conf else None,
                }
            )

    # Paired tests against "ours" on the intersection of qids.
    paired: list[dict[str, Any]] = []
    if "ours" in per_condition_rows:
        ours = {r["qid"]: r for r in per_condition_rows["ours"]}
        for condition, rows in per_condition_rows.items():
            if condition == "ours":
                continue
            other = {r["qid"]: r for r in rows}
            common = sorted(set(ours) & set(other))
            b = c = 0
            for qid in common:
                a_ok = bool(ours[qid].get("prediction", {}).get("correct"))
                b_ok = bool(other[qid].get("prediction", {}).get("correct"))
                if a_ok and not b_ok:
                    b += 1
                elif b_ok and not a_ok:
                    c += 1
            paired.append(
                {
                    "ours_correct_only": b,
                    "baseline_correct_only": c,
                    "n_paired": len(common),
                    "mcnemar_p": round(_mcnemar_exact(b, c), 6) if common else None,
                    "baseline": condition,
                }
            )
    return {
        "table": table,
        "paired_tests": paired,
        "backend": backend,
        "warning": (
            "MOCK BACKEND: numbers are plumbing tests, not model results."
            if backend == "mock"
            else None
        ),
    }


def write_outputs(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    table = result["table"]
    if table:
        with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    lines = []
    if result.get("warning"):
        lines.append(f"> WARNING: {result['warning']}\n")
    lines.append("| Condition | Task | n | Acc | 95% CI | Abstain | Selective | Coverage |")
    lines.append("|---|---|---:|---:|---|---:|---:|---:|")
    for row in table:
        lines.append(
            "| {condition} | {task} | {n} | {accuracy} | [{ci95_low}, {ci95_high}] | "
            "{abstention_rate} | {selective_accuracy} | {coverage} |".format(**row)
        )
    if result.get("paired_tests"):
        lines.append("\n### Paired McNemar vs ours\n")
        lines.append("| Baseline | n paired | ours only | baseline only | p |")
        lines.append("|---|---:|---:|---:|---:|")
        for row in result["paired_tests"]:
            lines.append(
                f"| {row['baseline']} | {row['n_paired']} | {row['ours_correct_only']} | "
                f"{row['baseline_correct_only']} | {row['mcnemar_p']} |"
            )
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_cli(args: Any) -> dict[str, Any]:
    from .config import load_config

    cfg = load_config(args.config)
    questions = load_questions(args.questions)
    result = aggregate(questions, resolve_results_dir(cfg) / "predictions", cfg.run.conditions, backend=cfg.llm.backend)
    write_outputs(result, resolve_results_dir(cfg) / "metrics")
    return result
