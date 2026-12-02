#!/usr/bin/env python3
"""Print a quick inventory of the local ScanNet snapshot (no heavy loading)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvspatial.config import load_config  # noqa: E402
from mvspatial.scannet import discover_frames, discover_mesh, discover_pth  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    for split in ("train", "val", "test"):
        refs = discover_pth(cfg.data.pth_root, [split])
        print(f"[pth] {split:5s}: {len(refs)} scenes")
    meshes = discover_mesh(cfg.data.scannet_root)
    print(f"[mesh] annotated: {len(meshes)} scenes")
    frames = discover_frames(cfg.data.scannet_root)
    print(f"[frames] real RGB-D: {len(frames)} test scenes (no instance labels)")
    for ref in frames:
        n = len([p for p in (ref.path / 'color').glob('*.jpg') if not p.name.startswith('._')])
        print(f"         {ref.scene_id}: {n} sampled frames")


if __name__ == "__main__":
    main()
