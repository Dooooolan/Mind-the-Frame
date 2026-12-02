import pytest

from mvspatial.config import load_config
from mvspatial.scannet import discover_pth, load_scene


def test_build_scene_questions_tasks_and_verification():
    cfg = load_config()
    refs = discover_pth(cfg.data.pth_root, ["train"])
    if not refs:
        pytest.skip("no local ScanNet .pth")
    from mvspatial.tasks import build_scene_questions
    from mvspatial.verify import verify_question

    scene = load_scene(refs[0])
    questions = build_scene_questions(scene, "train", cfg)
    if not questions:
        pytest.skip("scene too small for the current quotas")
    objects = {o.index: o for o in scene.objects(min_points=cfg.data.min_points)}
    assert all(q.task in {"frame_shift", "occlusion", "affordance"} for q in questions)
    for q in questions:
        result = verify_question(q.to_dict(), scene, objects)
        assert result["pass"], result
