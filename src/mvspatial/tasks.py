"""Benchmark construction: camera sampling and the three multi-view tasks.

The three tasks are designed so that single-view guessing is not enough:

* ``frame_shift``  -- world-frame east/west / north/south after a real camera
  rotation.  Both objects are visible in both views, so a single-image model
  has no excuse but still tends to use image-left/right.
* ``occlusion``    -- A is heavily occluded in view 1 but visible in view 2;
  the answer is the *occluder*, which is only recoverable across views.
* ``affordance``   -- support/placement plausibility (which object supports A,
  or is A on the floor).  ScanNet has no human-pose annotations, so the
  semantic axis is instantiated as object-placement common sense.

Ground truth is computed here from 3-D geometry but is stored in a separate
``gt`` block.  ``evidence.py`` never copies ``gt`` or any 3-D coordinate into
a prompt.

No rule-based solver is produced as a competitor.  Rules only appear as
offline ground-truth construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .config import Config
from .constants import AFFORDANCE_TASKS, NON_OCCLUDER_LABELS
from .geometry import (
    Camera,
    look_at_camera,
    region_3x3,
    relative_rotation_deg,
)
from .render import ViewObservation, observe_view
from .scannet import SceneData, SceneObject


# ---------------------------------------------------------------------------
# Camera sampling
# ---------------------------------------------------------------------------


def sample_cameras(scene: SceneData, cfg: Config, rng: np.random.RandomState) -> list[Camera]:
    """Sample an inward-looking ring of cameras inside the scanned room."""
    pts = scene.points
    if len(pts) < 100:
        return []
    # Floor/eye band: robust to ceiling and floor outliers.
    band = pts[(pts[:, 2] > 0.25) & (pts[:, 2] < 1.9)]
    if len(band) < 50:
        band = pts
    cx, cy = np.median(band[:, 0]), np.median(band[:, 1])
    dist = np.hypot(band[:, 0] - cx, band[:, 1] - cy)
    r90 = float(np.percentile(dist, cfg.views.radius_quantile))
    radius = max(1.0, cfg.views.radius_scale * r90)
    n = cfg.views.cameras_per_scene
    phase = rng.uniform(0, 2 * math.pi)
    cams: list[Camera] = []
    for i in range(n):
        # Two interleaved rings give both wide and close baselines.
        ring = radius if (i % 2 == 0) else 0.68 * radius
        ang = phase + 2 * math.pi * (i / n)
        eye = np.asarray([cx + ring * math.cos(ang), cy + ring * math.sin(ang), cfg.views.eye_height])
        jitter = rng.uniform(-0.25, 0.25, size=2)
        target = np.asarray(
            [cx + jitter[0], cy + jitter[1], cfg.views.target_height + rng.uniform(-0.1, 0.1)]
        )
        if np.linalg.norm(target - eye) < 0.6:
            continue
        cam = look_at_camera(
            eye,
            target,
            width=cfg.views.search_width,
            height=cfg.views.search_height,
            fov_deg=cfg.views.fov_deg,
        )
        cam.camera_id = f"c{i:02d}"
        cams.append(cam)
    return cams


def occlusion_cameras(scene: SceneData, objects: list[SceneObject], cfg: Config, rng: np.random.RandomState) -> list[Camera]:
    """Place cameras on the far side of a large object so it occludes a small one.

    A random ring of room-centre cameras produces very few genuine occlusion
    events (ScanNet rooms are mostly open).  These targeted poses guarantee
    that the "which object blocks A" question has a real answer, while the
    paired visible view still comes from the neutral ring.
    """
    targets = [o for o in objects if float(np.max(o.extent)) < 1.4]
    occluders = [
        o for o in objects if float(np.max(o.extent)) > 0.6 and o.label not in NON_OCCLUDER_LABELS
    ]
    candidates: list[tuple[SceneObject, SceneObject, float]] = []
    for a in targets:
        for b in occluders:
            if a.index == b.index:
                continue
            d = float(np.linalg.norm((a.centroid - b.centroid)[:2]))
            if 0.15 < d < 2.5:
                candidates.append((a, b, d))
    rng.shuffle(candidates)
    cams: list[Camera] = []
    for a, b, _ in candidates[:12]:
        direction = (b.centroid - a.centroid)[:2]
        n = float(np.linalg.norm(direction))
        if n < 1e-3:
            continue
        direction = direction / n
        eye = np.asarray(
            [b.centroid[0] + direction[0] * 1.7, b.centroid[1] + direction[1] * 1.7, 1.45]
        )
        target = np.asarray([a.centroid[0], a.centroid[1], max(0.6, float(a.min_xyz[2]) + 0.4)])
        cam = look_at_camera(
            eye,
            target,
            width=cfg.views.search_width,
            height=cfg.views.search_height,
            fov_deg=cfg.views.fov_deg,
        )
        cam.camera_id = f"o{len(cams):02d}"
        cams.append(cam)
    return cams


def full_resolution_camera(cam: Camera, cfg: Config) -> Camera:
    """Clone a search-resolution camera at the final image resolution."""
    return _rescale(cam, cfg.views.width, cfg.views.height, cfg.views.fov_deg)


def _rescale(cam: Camera, width: int, height: int, fov_deg: float) -> Camera:
    from .geometry import intrinsics_from_fov

    return Camera(
        pose_c2w=cam.pose_c2w.copy(),
        k=intrinsics_from_fov(width, height, fov_deg),
        width=width,
        height=height,
        camera_id=cam.camera_id,
    )


# ---------------------------------------------------------------------------
# Question container
# ---------------------------------------------------------------------------


@dataclass
class Question:
    qid: str
    scene_id: str
    split: str
    task: str
    question: str
    options: dict[str, str]
    answer: str  # letter
    answer_semantic: str
    objects: dict[str, int]  # role -> instance index
    views: dict[str, dict[str, Any]]
    gt: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "scene_id": self.scene_id,
            "split": self.split,
            "task": self.task,
            "question": self.question,
            "options": self.options,
            "answer": self.answer,
            "answer_semantic": self.answer_semantic,
            "objects": self.objects,
            "views": self.views,
            "gt": self.gt,
            "meta": self.meta,
        }


# ---------------------------------------------------------------------------
# Scene-level builder
# ---------------------------------------------------------------------------


def build_scene_questions(scene: SceneData, split: str, cfg: Config) -> list[Question]:
    """Build up to ``tasks.per_scene`` questions for one scene."""
    import hashlib

    seed = int.from_bytes(hashlib.md5(f"{scene.scene_id}:{cfg.tasks.seed}".encode()).digest()[:4], "little")
    rng = np.random.RandomState(seed)
    objects = scene.objects(min_points=cfg.data.min_points)
    if len(objects) < 5:
        return []
    cams = sample_cameras(scene, cfg, rng)
    cams.extend(occlusion_cameras(scene, objects, cfg, rng))
    if len(cams) < 4:
        return []

    views: list[ViewObservation] = []
    for cam in cams:
        obs, _ = observe_view(scene, objects, cam, radius=2, keep_rgb=False)
        if len(obs.visible_objects(0.2)) >= 3:
            views.append(obs)
    if len(views) < 4:
        return []

    pairs = _camera_pairs(views, cfg)
    if not pairs:
        return []
    # Neutral ring cameras only for frame-shift/support; targeted occlusion
    # cameras would give unnaturally oblique views for those tasks.
    neutral_pairs = [
        (i, j)
        for i, j in pairs
        if not views[i].camera.camera_id.startswith("o") and not views[j].camera.camera_id.startswith("o")
    ]

    quota = cfg.tasks.per_scene
    questions: list[Question] = []
    questions.extend(_frame_shift_questions(scene, split, views, neutral_pairs, objects, cfg, rng, quota.get("frame_shift", 3)))
    questions.extend(_occlusion_questions(scene, split, views, objects, cfg, rng, quota.get("occlusion", 2)))
    questions.extend(_affordance_questions(scene, split, views, neutral_pairs, objects, cfg, rng, quota.get("affordance", 2)))
    # Remove duplicate (task, object-set) pairs created by overlapping camera pairs.
    unique: list[Question] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for q in questions:
        key = (q.task, tuple(sorted(q.objects.values())))
        if key in seen:
            continue
        seen.add(key)
        unique.append(q)
    return unique[: max(1, sum(quota.values()))]


def _camera_pairs(views: list[ViewObservation], cfg: Config) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            rot = abs(relative_rotation_deg(views[i].camera, views[j].camera))
            if rot < 55.0 or rot > 180.0:
                continue
            shared = views[i].shared_objects(views[j], min_frac=0.35)
            if len(shared) >= cfg.views.min_shared_objects:
                pairs.append((i, j))
    # Prefer pairs with large baseline and many shared objects.
    pairs.sort(
        key=lambda ij: (
            -len(views[ij[0]].shared_objects(views[ij[1]], 0.35)),
            -float(np.linalg.norm(views[ij[0]].camera.eye - views[ij[1]].camera.eye)),
        )
    )
    return pairs[:300]


# ---------------------------------------------------------------------------
# Task 1: frame shift
# ---------------------------------------------------------------------------


def _frame_shift_questions(
    scene: SceneData,
    split: str,
    views: list[ViewObservation],
    pairs: list[tuple[int, int]],
    objects: list[SceneObject],
    cfg: Config,
    rng: np.random.RandomState,
    quota: int,
) -> list[Question]:
    by_id = {o.index: o for o in objects}
    ew: list[tuple[int, int, int, int, SceneObject, SceneObject]] = []
    ns: list[tuple[int, int, int, int, SceneObject, SceneObject]] = []
    for vi, vj in pairs:
        oi = views[vi]
        oj = views[vj]
        shared = oi.shared_objects(oj, min_frac=cfg.tasks.min_visible)
        for a_pos in range(len(shared)):
            for b_pos in range(a_pos + 1, len(shared)):
                a, b = by_id[shared[a_pos]], by_id[shared[b_pos]]
                dx = float(a.centroid[0] - b.centroid[0])
                dy = float(a.centroid[1] - b.centroid[1])
                sep = cfg.tasks.direction_min_sep_m
                ortho = cfg.tasks.direction_max_orthogonal_m
                if abs(dx) >= sep and abs(dy) <= ortho * abs(dx):
                    ew.append((vi, vj, a.index, b.index, a, b))
                elif abs(dy) >= sep and abs(dx) <= ortho * abs(dy):
                    ns.append((vi, vj, a.index, b.index, a, b))
    rng.shuffle(ew)
    rng.shuffle(ns)
    # Balance east/west and north/south.  A quota of 3 alternates 2+1 / 1+2
    # across scenes so the aggregate is close to 50/50.
    n_ew = quota // 2
    if quota % 2 == 1 and rng.rand() < 0.5:
        n_ew += 1
    picks = ew[:n_ew] + ns[: quota - n_ew]
    if len(picks) < quota:
        picks += (ew[n_ew:] + ns[max(0, quota - n_ew):])[: quota - len(picks)]
    rng.shuffle(picks)
    out: list[Question] = []
    for n, (vi, vj, a, b, oa, ob) in enumerate(picks):
        axis = "east" if abs(oa.centroid[0] - ob.centroid[0]) >= abs(oa.centroid[1] - ob.centroid[1]) else "north"
        if axis == "east":
            gold = "east" if oa.centroid[0] > ob.centroid[0] else "west"
            question = (
                f"In the room's fixed world frame, is O{oa.index} (a {oa.label}) east or west of "
                f"O{ob.index} (a {ob.label})? O{oa.index} and O{ob.index} are the two objects highlighted in both views."
            )
            options_sem = ["east", "west", "uncertain"]
            text = {"east": f"O{oa.index} is east of O{ob.index}", "west": f"O{oa.index} is west of O{ob.index}", "uncertain": "Cannot be determined"}
        else:
            gold = "north" if oa.centroid[1] > ob.centroid[1] else "south"
            question = (
                f"In the room's fixed world frame, is O{oa.index} (a {oa.label}) north or south of "
                f"O{ob.index} (a {ob.label})? O{oa.index} and O{ob.index} are the two objects highlighted in both views."
            )
            options_sem = ["north", "south", "uncertain"]
            text = {"north": f"O{oa.index} is north of O{ob.index}", "south": f"O{oa.index} is south of O{ob.index}", "uncertain": "Cannot be determined"}
        options, answer = _make_options(options_sem, gold, text, rng)
        out.append(
            Question(
                qid=f"{scene.scene_id}-fs-{n:03d}",
                scene_id=scene.scene_id,
                split=split,
                task="frame_shift",
                question=question,
                options=options,
                answer=answer,
                answer_semantic=gold,
                objects={"O1": a, "O2": b},
                views={
                    "v1": _view_payload(views[vi], [oa, ob], cfg),
                    "v2": _view_payload(views[vj], [oa, ob], cfg),
                },
                gt={
                    "axis": axis,
                    "delta_xy_m": [round(float(oa.centroid[0] - ob.centroid[0]), 3), round(float(oa.centroid[1] - ob.centroid[1]), 3)],
                    "camera_rotation_deg": round(relative_rotation_deg(views[vi].camera, views[vj].camera), 1),
                },
                meta={"view1_camera": vi, "view2_camera": vj, "option_ids": [oa.index, ob.index]},
            )
        )
    return out


# ---------------------------------------------------------------------------
# Task 2: cross-view occlusion attribution
# ---------------------------------------------------------------------------


def _occlusion_questions(
    scene: SceneData,
    split: str,
    views: list[ViewObservation],
    objects: list[SceneObject],
    cfg: Config,
    rng: np.random.RandomState,
    quota: int,
) -> list[Question]:
    by_id = {o.index: o for o in objects}
    candidates: list[tuple[int, int, int, int, int]] = []  # vi(hidden), vj(visible), A, B, region
    for vi, obs_hidden in enumerate(views):
        for vj, obs_visible in enumerate(views):
            if vi == vj:
                continue
            rot = abs(relative_rotation_deg(obs_hidden.camera, obs_visible.camera))
            if rot < 35.0:
                continue
            for a_idx, a_obs in obs_hidden.objects.items():
                if a_idx not in by_id or a_obs.visible_frac > cfg.tasks.occlusion_hidden_max:
                    continue
                if a_obs.in_frame / max(1, a_obs.n_points) < 0.25:
                    continue  # out of frame, not occluded
                b_idx = a_obs.top_occluder()
                if b_idx is None or b_idx not in by_id or b_idx == a_idx:
                    continue
                if by_id[b_idx].label in NON_OCCLUDER_LABELS:
                    continue
                b_occ = a_obs.occluders.get(b_idx, 0) / max(1, a_obs.in_frame)
                if b_occ < cfg.tasks.occlusion_occluder_min:
                    continue
                b_view = obs_hidden.objects.get(b_idx)
                if b_view is None or b_view.visible_frac < 0.30:
                    continue
                a_visible = obs_visible.objects.get(a_idx)
                if a_visible is None or a_visible.visible_frac < 0.30:
                    continue
                if not a_obs.amodal_bbox:
                    continue
                candidates.append((vi, vj, a_idx, b_idx, 0))
    if not candidates:
        return []
    rng.shuffle(candidates)
    out: list[Question] = []
    seen: set[tuple[int, int]] = set()
    for vi, vj, a_idx, b_idx, _ in candidates:
        if (a_idx, b_idx) in seen:
            continue
        seen.add((a_idx, b_idx))
        if len(out) >= quota:
            break
        a, b = by_id[a_idx], by_id[b_idx]
        obs_hidden, obs_visible = views[vi], views[vj]
        if obs_visible.objects[a_idx].bbox is None:
            continue
        distractors = [
            o.index
            for o in obs_hidden.visible_objects(0.25)
            if o.index not in {a_idx, b_idx} and o.label != "object"
        ]
        rng.shuffle(distractors)
        distractors = distractors[:3]
        if len(distractors) < 2:
            continue
        option_ids = [b_idx] + distractors
        rng.shuffle(option_ids)
        labels = {i: by_id[i].label for i in option_ids}
        options_sem = [f"O{i}" for i in option_ids] + ["uncertain"]
        text = {f"O{i}": f"{labels[i]} (O{i})" for i in option_ids}
        text["uncertain"] = "Cannot be determined"
        gold = f"O{b_idx}"
        options, answer = _make_options(options_sem, gold, text, rng)
        region = region_3x3(obs_hidden.objects[a_idx].amodal_bbox, obs_hidden.camera)  # type: ignore[arg-type]
        question = (
            f"In view 1, O{a_idx} (a {a.label}) is almost completely hidden; in view 2 it is visible. "
            f"Which object is blocking O{a_idx} in view 1? It would appear in the {region} region of view 1."
        )
        out.append(
            Question(
                qid=f"{scene.scene_id}-oc-{len(out):03d}",
                scene_id=scene.scene_id,
                split=split,
                task="occlusion",
                question=question,
                options=options,
                answer=answer,
                answer_semantic=gold,
                objects={"A": a_idx, "B": b_idx},
                views={
                    "v1": _view_payload(obs_hidden, [a, b], cfg, must_include=set(option_ids)),
                    "v2": _view_payload(obs_visible, [a, b], cfg, must_include=set(option_ids)),
                },
                gt={
                    "occluder": int(b_idx),
                    "occluder_label": b.label,
                    "hidden_visible_frac": round(float(obs_hidden.objects[a_idx].visible_frac), 3),
                    "visible_visible_frac": round(float(obs_visible.objects[a_idx].visible_frac), 3),
                    "region": region,
                    "camera_rotation_deg": round(relative_rotation_deg(obs_hidden.camera, obs_visible.camera), 1),
                },
                meta={"view1_camera": vi, "view2_camera": vj, "option_ids": [a_idx, b_idx]},
            )
        )
    return out[:quota]


# ---------------------------------------------------------------------------
# Task 3: support / placement (semantic-affordance axis)
# ---------------------------------------------------------------------------


def _affordance_questions(
    scene: SceneData,
    split: str,
    views: list[ViewObservation],
    pairs: list[tuple[int, int]],
    objects: list[SceneObject],
    cfg: Config,
    rng: np.random.RandomState,
    quota: int,
) -> list[Question]:
    """Semantic-affordance question: which object would a person use for an action?

    A human-pose question ("is the person sitting on the chair in a normal
    pose?") cannot be built from ScanNet because the dataset has no human-pose
    annotations.  The closest faithful instantiation is functional affordance:
    the model must pick the object that affords "sit / put a cup / sleep /
    store books" from a set of scene-grounded distractors.  The label ->
    function mapping is never shown to the model.
    """
    by_id = {o.index: o for o in objects}
    functions = list(AFFORDANCE_TASKS)
    rng.shuffle(functions)
    out: list[Question] = []
    used: set[int] = set()
    for fn in functions:
        if len(out) >= quota:
            break
        spec = AFFORDANCE_TASKS[fn]
        preferred = set(spec["labels"])
        chosen = None
        for vi, vj in pairs:
            shared = views[vi].shared_objects(views[vj], min_frac=0.30)
            targets = [i for i in shared if i not in used and by_id[i].label in preferred]
            others = [i for i in shared if i not in used and by_id[i].label not in preferred]
            if len(targets) >= 1 and len(others) >= 2:
                chosen = (vi, vj, targets[0], others)
                break
        if chosen is None:
            continue
        vi, vj, a_idx, others = chosen
        used.add(a_idx)
        rng.shuffle(others)
        option_ids = [a_idx] + others[:2]
        rng.shuffle(option_ids)
        labels = {i: by_id[i].label for i in option_ids}
        options_sem = [f"O{i}" for i in option_ids] + ["uncertain"]
        text = {f"O{i}": f"{labels[i]} (O{i})" for i in option_ids}
        text["uncertain"] = "Cannot be determined"
        gold = f"O{a_idx}"
        options, answer = _make_options(options_sem, gold, text, rng)
        a = by_id[a_idx]
        question = (
            f"A person in this room wants to {spec['action']}. "
            f"Which object shown in both views is the most suitable for that action?"
        )
        out.append(
            Question(
                qid=f"{scene.scene_id}-af-{len(out):03d}",
                scene_id=scene.scene_id,
                split=split,
                task="affordance",
                question=question,
                options=options,
                answer=answer,
                answer_semantic=gold,
                objects={"A": a_idx},
                views={
                    "v1": _view_payload(views[vi], [a], cfg, must_include=set(option_ids)),
                    "v2": _view_payload(views[vj], [a], cfg, must_include=set(option_ids)),
                },
                gt={"function": fn, "target_label": a.label, "preferred_labels": sorted(preferred)},
                meta={"view1_camera": vi, "view2_camera": vj, "option_ids": option_ids},
            )
        )
    return out[:quota]


def _view_payload(
    view: ViewObservation,
    queried: Iterable[SceneObject],
    cfg: Config,
    must_include: set[int] | None = None,
) -> dict[str, Any]:
    """Normalised, coordinate-free per-view payload used by the prompt layer."""
    queried_ids = {o.index for o in queried}
    must = set(must_include or set()) | queried_ids
    order = sorted(
        view.objects.values(),
        key=lambda ob: (ob.index not in must, -ob.visible_frac, ob.index),
    )
    entries = []
    for ob in order:
        if ob.bbox is None and ob.index not in must:
            continue
        if ob.visible_frac < 0.08 and ob.index not in must:
            continue
        if len(entries) >= cfg.prompt.max_objects_per_view and ob.index not in must:
            continue
        entry = {
            "index": int(ob.index),
            "label": ob.label,
            "visible_frac": round(float(ob.visible_frac), 2),
            "bbox": _norm_bbox(ob.bbox, view.camera),
        }
        if ob.index in queried_ids:
            entry["queried"] = True
        if ob.index in must:
            entry["amodal_bbox"] = _norm_bbox(ob.amodal_bbox, view.camera)
            entry["region"] = region_3x3(ob.amodal_bbox, view.camera) if ob.amodal_bbox else None
        entries.append(entry)
    return {
        "camera": view.camera.to_dict(),
        "objects": entries,
    }


def _norm_bbox(bbox: list[float] | None, camera: Camera) -> list[float] | None:
    if bbox is None:
        return None
    return [
        round(bbox[0] / camera.width, 3),
        round(bbox[1] / camera.height, 3),
        round(bbox[2] / camera.width, 3),
        round(bbox[3] / camera.height, 3),
    ]


def _make_options(
    semantics: list[str],
    gold: str,
    text: dict[str, str],
    rng: np.random.RandomState,
) -> tuple[dict[str, str], str]:
    """Shuffle option semantics, return letter -> text and the gold letter."""
    values = list(semantics)
    rng.shuffle(values)
    letters = "ABCDE"
    options = {letters[i]: text[v] for i, v in enumerate(values)}
    answer = letters[values.index(gold)]
    return options, answer
