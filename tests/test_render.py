import numpy as np

from mvspatial.geometry import look_at_camera
from mvspatial.render import observe_view
from mvspatial.scannet import SceneData, SceneObject


def _scene() -> SceneData:
    rng = np.random.RandomState(0)
    # Two thin vertical planes in front of the camera at x=2 (B) and x=4 (A).
    b = np.stack([np.full(400, 2.0), rng.uniform(-0.5, 0.5, 400), rng.uniform(0.0, 1.0, 400)], axis=1)
    a = np.stack([np.full(400, 4.0), rng.uniform(-0.5, 0.5, 400), rng.uniform(0.0, 1.0, 400)], axis=1)
    pts = np.concatenate([b, a]).astype(np.float32)
    inst = np.array([0] * 400 + [1] * 400, dtype=np.int32)
    colors = np.full((800, 3), 128, dtype=np.uint8)
    return SceneData(
        scene_id="synthetic",
        split="test",
        source="synthetic",
        points=pts,
        colors=colors,
        instance=inst,
        semantic=np.zeros(800, dtype=np.int16),
        label_names={0: "table", 1: "chair"},
    )


def test_occlusion_by_depth_buffer():
    scene = _scene()
    objects = [
        SceneObject(0, "table", np.arange(0, 400), np.array([2, -0.5, 0]), np.array([2, 0.5, 1]), np.array([2, 0, 0.5]), 400),
        SceneObject(1, "chair", np.arange(400, 800), np.array([4, -0.5, 0]), np.array([4, 0.5, 1]), np.array([4, 0, 0.5]), 400),
    ]
    cam = look_at_camera([0, 0, 0], [5, 0, 0.5], width=320, height=240)
    obs, render = observe_view(scene, objects, cam, radius=2, keep_rgb=True)
    assert render is not None
    assert obs.objects[1].visible_frac < 0.8
    assert obs.objects[1].top_occluder() == 0
