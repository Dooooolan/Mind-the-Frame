#!/usr/bin/env python3
"""Load Qwen2-VL, answer one tiny image prompt, then unload.

This is the only script that intentionally touches the GPU.  It exists to
prove the installation works; the benchmark runner is separate.

    PYTHONPATH=src python3 scripts/qwen_smoke_test.py \
        --image data/views/<scene_id>/<camera_id>.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvspatial.config import load_config  # noqa: E402
from mvspatial.llm import QwenVLBackend  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "qwen2vl.yaml"))
    parser.add_argument("--image", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--prompt", default="Describe this indoor scene in one sentence.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device:
        cfg.llm.device = args.device
    image = args.image
    if not image:
        candidates = sorted((ROOT / "data" / "views").rglob("*.png"))
        if not candidates:
            raise SystemExit("no rendered image found; build the benchmark first")
        image = str(candidates[0])
    backend = QwenVLBackend(cfg)
    try:
        response = backend.generate(
            "You are a concise visual assistant.",
            args.prompt,
            [image],
            meta={},
        )
        print("MODEL:", cfg.llm.model)
        print("DEVICE:", cfg.llm.device)
        print("IMAGE:", image)
        print("RESPONSE:", response.text)
        print("META:", response.meta)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
