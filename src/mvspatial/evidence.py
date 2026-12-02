"""Prompt-facing evidence: coordinate-free, condition-aware.

This module is the *only* bridge between the 3-D question record and the
language model.  It deliberately drops:

* ``pose_c2w`` / intrinsics / any ``x, y, z`` of objects or cameras;
* the ``gt`` block (answer, occluder id, support relation);
* full-resolution pixel boxes that would be meaningless to a text model.

What remains is exactly what a careful annotator could write down from the two
photos: object labels, normalised 2-D boxes, visible fractions, a coarse
compass heading, and (for the proposed system only) the relative camera turn.
"""

from __future__ import annotations

from typing import Any

from .config import Config


# Conditions that receive the relative-viewpoint cue (the "plugin").
HINT_CONDITIONS = {"ours", "ours_no_cot", "ours_no_abstain"}


def build_evidence(question: dict[str, Any], condition: str, cfg: Config) -> dict[str, Any]:
    """Return a JSON-serialisable evidence block for one condition."""
    view_keys = ["v1"] if condition == "single_view" else ["v1", "v2"]
    out: dict[str, Any] = {"views": {}}

    for key in view_keys:
        view = question["views"][key]
        camera = view.get("camera", {})
        # Only the coarse compass heading is exposed.  The raw pose is not.
        objects = [
            {
                "id": f"O{entry['index']}",
                "label": entry["label"],
                "bbox_norm_ltrb": entry.get("bbox"),
                "visible": entry.get("visible_frac"),
            }
            for entry in view.get("objects", [])
        ]
        heading = camera.get("compass", "unknown")
        if key == "v2" and condition not in HINT_CONDITIONS:
            # The second camera's orientation is exactly the plugin signal:
            # direct/cot baselines must infer it, so do not leak the compass.
            heading = "unknown"
        out["views"][key] = {
            "heading": heading,
            "objects": objects,
        }

    # The world-frame reference (view 1 heading) is part of the task
    # definition, not of the plugin: every condition gets it.
    if condition != "single_view":
        if condition in HINT_CONDITIONS:
            rot = question.get("gt", {}).get("camera_rotation_deg")
            if rot is None:
                cue = f"View 1 faces {question['views']['v1'].get('camera', {}).get('compass', 'unknown')}; view 2 faces {question['views']['v2'].get('camera', {}).get('compass', 'unknown')}."
            else:
                cue = (
                    f"View 2 is the same room seen after turning the camera "
                    f"{abs(round(float(rot), 0)):.0f} degrees "
                    f"{'clockwise' if rot >= 0 else 'counter-clockwise'} from view 1."
                )
            out["viewpoint_cue"] = {
                "summary": cue,
                "view2_heading": question["views"]["v2"].get("camera", {}).get("compass", "unknown"),
            }
        else:
            out["viewpoint_cue"] = {
                "summary": "The two views come from different, unknown camera orientations.",
            }
    return out


def evidence_to_text(evidence: dict[str, Any]) -> str:
    """Render evidence as compact, deterministic JSON text."""
    import json

    return json.dumps(evidence, indent=2, ensure_ascii=False, sort_keys=True)


# Guard used by tests and ``verify.py``.  If any of these keys appear in a
# prompt, a 3-D coordinate has leaked into the model input.
FORBIDDEN_KEYS = {"pose_c2w", "pose", "k", "intrinsics", "coord", "xyz", "x_m", "y_m", "z_m", "depth_m"}
