"""Independent verification of the benchmark and prompt audit.

The verifier does **not** import the question builder.  It reloads the raw
ScanNet point cloud and the stored camera poses, recomputes the answer, and
compares it with the gold label that was written by ``tasks.py``.

It also walks every prompt for forbidden 3-D keys (``pose``, ``coord``,
``x``, ``y``, ``z``, ``depth_m``), enforcing that no 3-D coordinate is ever
fed to the LLM.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .config import Config, load_config
from .geometry import Camera
from .prompts import build_prompt
from .render import observe_view
from .runner import load_questions
from .scannet import SceneData, SceneObject, discover_mesh, discover_pth, load_scene

FORBIDDEN_KEYS = {
    "pose",
    "pose_c2w",
    "k",
    "intrinsics",
    "coord",
    "coordinates",
    "x",
    "y",
    "z",
    "depth_m",
    "xyz",
}


def build_scene_index(cfg: Config) -> dict[str, Any]:
    index: dict[str, Any] = {}
    for ref in discover_pth(cfg.data.pth_root, cfg.data.splits) + discover_mesh(cfg.data.scannet_root):
        index.setdefault(ref.scene_id, ref)
    return index


def verify_question(q: dict[str, Any], scene: SceneData, objects: dict[int, SceneObject]) -> dict[str, Any]:
    task = q["task"]
    result: dict[str, Any] = {"qid": q["qid"], "task": task, "check": "", "expected": q.get("answer_semantic"), "recomputed": None, "pass": False, "note": ""}
    try:
        if task == "frame_shift":
            a = objects[int(q["objects"]["O1"])]
            b = objects[int(q["objects"]["O2"])]
            dx = float(a.centroid[0] - b.centroid[0])
            dy = float(a.centroid[1] - b.centroid[1])
            axis = "east" if abs(dx) >= abs(dy) else "north"
            expected = ("east" if dx > 0 else "west") if axis == "east" else ("north" if dy > 0 else "south")
            result["check"] = f"world_direction({axis})"
            result["recomputed"] = expected
            result["pass"] = expected == q.get("answer_semantic")
        elif task == "occlusion":
            a_idx = int(q["objects"]["A"])
            b_idx = int(q["objects"]["B"])
            cam = Camera.from_dict(q["views"]["v1"]["camera"])
            obs, _ = observe_view(scene, list(objects.values()), cam, radius=2, keep_rgb=False)
            a_obs = obs.objects.get(a_idx)
            recomputed = a_obs.top_occluder() if a_obs else None
            result["check"] = "occluder_from_depth_buffer"
            result["recomputed"] = f"O{recomputed}" if recomputed is not None else None
            result["pass"] = recomputed == b_idx
            if a_obs:
                result["note"] = f"visible_frac={a_obs.visible_frac:.2f}"
        elif task == "affordance":
            fn = q.get("gt", {}).get("function", "")
            preferred = set(q.get("gt", {}).get("preferred_labels", []))
            a = objects[int(q["objects"]["A"])]
            recomputed = f"O{a.index}" if a.label in preferred else None
            result["check"] = f"affordance({fn})"
            result["recomputed"] = recomputed
            result["pass"] = recomputed == q.get("answer_semantic")
        else:
            result["note"] = "unknown task"
    except Exception as exc:
        result["note"] = repr(exc)
    return result


def _walk_keys(value: Any, found: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in FORBIDDEN_KEYS:
                found.add(str(key))
            _walk_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _walk_keys(item, found)


def audit_prompt(q: dict[str, Any], cfg: Config) -> list[str]:
    problems: list[str] = []
    for condition in cfg.run.conditions:
        prompt = build_prompt(q, condition, cfg)
        found: set[str] = set()
        _walk_keys(prompt.evidence, found)
        if found:
            problems.append(f"{condition}: forbidden evidence keys {sorted(found)}")
        text = prompt.user
        for token in ('"pose_c2w"', '"coord"', '"intrinsics"', '"depth_m"'):
            if token in text:
                problems.append(f"{condition}: forbidden token {token}")
    return problems


def verify_all(questions: list[dict[str, Any]], cfg: Config) -> dict[str, Any]:
    index = build_scene_index(cfg)
    cache: dict[str, tuple[SceneData, dict[int, SceneObject]]] = {}
    rows: list[dict[str, Any]] = []
    prompt_issues: list[dict[str, Any]] = []
    for q in questions:
        sid = q["scene_id"]
        if sid not in cache:
            ref = index.get(sid)
            if ref is None:
                rows.append({"qid": q["qid"], "task": q["task"], "check": "load_scene", "expected": q.get("answer_semantic"), "recomputed": None, "pass": False, "note": "scene not found"})
                continue
            scene = load_scene(ref)
            cache[sid] = (scene, {o.index: o for o in scene.objects(min_points=cfg.data.min_points)})
        scene, objects = cache[sid]
        rows.append(verify_question(q, scene, objects))
        issues = audit_prompt(q, cfg)
        if issues:
            prompt_issues.append({"qid": q["qid"], "issues": issues})
    pass_rate = sum(1 for r in rows if r.get("pass")) / max(1, len(rows))
    summary = {
        "n_questions": len(rows),
        "n_pass": sum(1 for r in rows if r.get("pass")),
        "pass_rate": round(pass_rate, 4),
        "by_task": {},
        "prompt_audit_failures": len(prompt_issues),
        "prompt_audit": prompt_issues[:20],
    }
    for task in sorted({r["task"] for r in rows}):
        subset = [r for r in rows if r["task"] == task]
        summary["by_task"][task] = {
            "n": len(subset),
            "pass_rate": round(sum(1 for r in subset if r.get("pass")) / max(1, len(subset)), 4),
        }
    return {"summary": summary, "rows": rows}


def write_verification(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verification_summary.json").write_text(json.dumps(result["summary"], indent=2, ensure_ascii=False), encoding="utf-8")
    rows = result["rows"]
    if rows:
        with (out_dir / "verification_table.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def verify_cli(args: Any) -> dict[str, Any]:
    cfg = load_config(args.config)
    questions = load_questions(args.questions)
    result = verify_all(questions, cfg)
    write_verification(result, Path(args.out) if args.out else Path("results/verification"))
    return result
