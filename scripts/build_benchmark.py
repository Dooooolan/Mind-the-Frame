#!/usr/bin/env python3
"""Build the multi-view ScanNet benchmark (no LLM calls).

Scenes come from the local ScanNet snapshot.  Point-cloud ``.pth`` scenes are
preferred because they are the only local source with both instance labels and
enough geometry to synthesise viewpoints.
Each scene yields frame-shift, occlusion and support questions.
Question records keep cameras/GT for verification; prompts later drop all of it.

Usage
-----
    PYTHONPATH=src python3 scripts/build_benchmark.py --limit-scenes 3
    PYTHONPATH=src python3 scripts/build_benchmark.py --no-images
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvspatial.config import Config, load_config, resolve_data_dir  # noqa: E402
from mvspatial.geometry import Camera  # noqa: E402
from mvspatial.render import draw_annotations, observe_view  # noqa: E402
from mvspatial.scannet import (  # noqa: E402
    SceneRef,
    discover_mesh,
    discover_pth,
    load_scene,
    select_scenes,
    stable_bucket,
)
from mvspatial.tasks import build_scene_questions, full_resolution_camera  # noqa: E402


def collect_refs(cfg: Config, limit_scenes: int = 0) -> list[SceneRef]:
    pth_root = Path(cfg.data.pth_root)
    use_pth = cfg.data.source in {"auto", "pth"} and (pth_root / "train").is_dir()
    if use_pth:
        train = select_scenes(
            discover_pth(pth_root, ["train"]),
            limit_scenes or cfg.data.max_train_scenes,
            seed=cfg.data.scene_seed,
            per_room=cfg.data.per_room,
        )
        val = select_scenes(
            discover_pth(pth_root, ["val"]),
            cfg.data.max_val_scenes,
            seed=cfg.data.scene_seed + 1,
            per_room=cfg.data.per_room,
        )
        refs = train + val
        if limit_scenes:
            refs = refs[:limit_scenes]
        return refs
    # Fallback: the 10 annotated meshes that ship with scanetV2_1.
    mesh = discover_mesh(cfg.data.scannet_root)
    for ref in mesh:
        bucket = stable_bucket(ref.room_id)
        ref.split = "train" if bucket < 70 else ("val" if bucket < 85 else "test")
    mesh.sort(key=lambda r: (r.split, r.scene_id))
    return mesh[: limit_scenes or cfg.data.max_scenes]


def attach_images(
    questions: list[dict],
    scenes: dict[str, object],
    cfg: Config,
    data_dir: Path,
    cache: dict[tuple[str, str], str],
) -> int:
    n = 0
    for q in questions:
        scene = scenes[q["scene_id"]]
        objects = scene.objects(min_points=cfg.data.min_points)  # type: ignore[attr-defined]
        for key in ("v1", "v2"):
            view = q["views"][key]
            camera_id = view["camera"].get("camera_id", key)
            ck = (q["scene_id"], str(camera_id))
            if ck in cache:
                view["image"] = cache[ck]
                continue
            cam = full_resolution_camera(Camera.from_dict(view["camera"]), cfg)
            obs, render = observe_view(scene, objects, cam, radius=2, keep_rgb=True)  # type: ignore[arg-type]
            if render is None:
                continue
            rel = f"views/{q['scene_id']}/{camera_id}.png"
            path = data_dir / rel
            keep = set(q.get("objects", {}).values()) | set(q.get("meta", {}).get("option_ids", []))
            draw_annotations(render.rgb, obs, path, keep_ids=keep)
            view["image"] = rel
            cache[ck] = rel
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--limit-scenes", type=int, default=0)
    parser.add_argument("--source", choices=["auto", "pth", "mesh"], default=None)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.source:
        cfg.data.source = args.source
    data_dir = Path(args.out) if args.out else resolve_data_dir(cfg)
    data_dir.mkdir(parents=True, exist_ok=True)

    refs = collect_refs(cfg, args.limit_scenes)
    print(f"[build] {len(refs)} scenes: {[r.scene_id for r in refs]}")
    questions: list[dict] = []
    scenes = {}
    scene_rows = []
    started = time.time()
    for ref in refs:
        scene = load_scene(ref)
        scenes[ref.scene_id] = scene
        qs = build_scene_questions(scene, ref.split, cfg)
        questions.extend(q.to_dict() for q in qs)
        scene_rows.append(
            {
                "scene_id": ref.scene_id,
                "split": ref.split,
                "source": ref.source,
                "n_objects": len(scene.objects(min_points=cfg.data.min_points)),
                "n_questions": len(qs),
                "meta": scene.meta(),
            }
        )
        print(f"[build] {ref.scene_id}: {len(qs)} questions")

    if cfg.tasks.max_questions and len(questions) > cfg.tasks.max_questions:
        # Keep task balance when truncating.
        rng = np.random.RandomState(cfg.tasks.seed)
        rng.shuffle(questions)
        questions = questions[: cfg.tasks.max_questions]

    n_images = 0
    if cfg.run.render_images and not args.no_images:
        cache: dict[tuple[str, str], str] = {}
        n_images = attach_images(questions, scenes, cfg, data_dir, cache)

    out = data_dir / "questions.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    by_task: dict[str, int] = {}
    by_split: dict[str, int] = {}
    for q in questions:
        by_task[q["task"]] = by_task.get(q["task"], 0) + 1
        by_split[q["split"]] = by_split.get(q["split"], 0) + 1
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(time.time() - started, 2),
        "n_scenes": len(refs),
        "n_questions": len(questions),
        "n_images": n_images,
        "by_task": by_task,
        "by_split": by_split,
        "config": cfg.to_dict(),
        "scenes": scene_rows,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build] wrote {len(questions)} questions -> {out}")
    print(f"[build] tasks={by_task} splits={by_split} images={n_images}")


if __name__ == "__main__":
    main()
