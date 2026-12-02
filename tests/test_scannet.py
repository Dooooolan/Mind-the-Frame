from pathlib import Path

import pytest

from mvspatial.config import load_config
from mvspatial.scannet import discover_pth, load_mesh_scene, load_pth_scene, read_ply_vertices


def test_pth_loader():
    cfg = load_config()
    refs = discover_pth(cfg.data.pth_root, ["train"])
    if not refs:
        pytest.skip("no local ScanNet .pth")
    scene = load_pth_scene(refs[0].path, "train")
    assert scene.n_points > 1000
    assert scene.points.shape[1] == 3
    assert scene.instance.shape[0] == scene.n_points
    assert scene.objects(min_points=150)


def test_mesh_loader_and_ply():
    cfg = load_config()
    root = Path(cfg.data.scannet_root) / "scans"
    if not root.is_dir():
        pytest.skip("no annotated mesh directory")
    scene_dir = next((p for p in sorted(root.iterdir()) if p.is_dir() and any(p.glob("*.aggregation.json"))), None)
    if scene_dir is None:
        pytest.skip("no annotated mesh")
    ply = next(p for p in sorted(scene_dir.glob("*_vh_clean_2.labels.ply")) if not p.name.startswith("._"))
    verts = read_ply_vertices(ply)
    assert "x" in verts and "label" in verts
    scene = load_mesh_scene(scene_dir, "train")
    assert scene.n_points == len(verts["x"])
    assert scene.objects(min_points=150)
