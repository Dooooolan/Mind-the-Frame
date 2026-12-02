import json

from mvspatial.config import load_config
from mvspatial.prompts import build_prompt

QUESTION = {
    "qid": "demo-1",
    "scene_id": "scene0000_00",
    "split": "train",
    "task": "frame_shift",
    "question": "Is O1 east or west of O2?",
    "options": {"A": "east", "B": "west", "C": "Cannot be determined"},
    "answer": "A",
    "answer_semantic": "east",
    "objects": {"O1": 1, "O2": 2},
    "views": {
        "v1": {
            "camera": {"compass": "north", "camera_id": "c00", "heading_deg": 0.0},
            "objects": [
                {"index": 1, "label": "chair", "bbox": [0.1, 0.2, 0.3, 0.4], "visible_frac": 1.0},
                {"index": 2, "label": "table", "bbox": [0.5, 0.2, 0.7, 0.4], "visible_frac": 1.0},
            ],
        },
        "v2": {
            "camera": {"compass": "east", "camera_id": "c06", "heading_deg": 90.0},
            "objects": [
                {"index": 1, "label": "chair", "bbox": [0.2, 0.2, 0.4, 0.4], "visible_frac": 0.9},
                {"index": 2, "label": "table", "bbox": [0.6, 0.2, 0.8, 0.4], "visible_frac": 0.9},
            ],
        },
    },
    "gt": {"camera_rotation_deg": 90.0},
    "meta": {"option_ids": [1, 2]},
}


def test_single_view_only_has_v1():
    cfg = load_config()
    prompt = build_prompt(QUESTION, "single_view", cfg)
    assert set(prompt.evidence["views"]) == {"v1"}
    assert "viewpoint_cue" not in prompt.evidence


def test_ours_has_viewpoint_cue_and_no_coordinates():
    cfg = load_config()
    prompt = build_prompt(QUESTION, "ours", cfg)
    assert "viewpoint_cue" in prompt.evidence
    text = json.dumps(prompt.evidence)
    for bad in ('"pose"', '"coord"', '"x":', '"y":', '"z":', "pose_c2w"):
        assert bad not in text
    assert "turning the camera" in prompt.evidence["viewpoint_cue"]["summary"]
    assert "Step 1" in prompt.user


def test_direct_has_no_rotation_cue():
    cfg = load_config()
    prompt = build_prompt(QUESTION, "direct_multi", cfg)
    assert "unknown camera orientations" in prompt.evidence["viewpoint_cue"]["summary"]
    assert prompt.evidence["views"]["v2"]["heading"] == "unknown"


def test_no_abstain_instruction():
    cfg = load_config()
    prompt = build_prompt(QUESTION, "ours_no_abstain", cfg)
    assert "Do NOT choose" in prompt.user
