"""Typed configuration for the multi-view benchmark.

Kept deliberately small and explicit so the report can list every knob that
produced a number (dataset root, split, camera count, prompt variant, model
id, temperature, seed).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass
class DataConfig:
    scannet_root: str = "/path/to/ScanNet"
    pth_root: str = "/path/to/ScanNet"
    source: str = "auto"  # auto | pth | mesh
    splits: list[str] = field(default_factory=lambda: ["train", "val"])
    max_scenes: int = 40
    max_train_scenes: int = 32
    max_val_scenes: int = 8
    per_room: int = 1
    min_points: int = 150
    scene_seed: int = 4207


@dataclass
class ViewConfig:
    width: int = 640
    height: int = 480
    fov_deg: float = 60.0
    search_width: int = 320
    search_height: int = 240
    cameras_per_scene: int = 24
    radius_quantile: float = 82.0
    radius_scale: float = 0.55
    eye_height: float = 1.55
    target_height: float = 1.05
    min_shared_objects: int = 4


@dataclass
class TaskConfig:
    per_scene: dict[str, int] = field(
        default_factory=lambda: {"frame_shift": 3, "occlusion": 2, "affordance": 2}
    )
    seed: int = 4207
    min_visible: float = 0.45
    occlusion_hidden_max: float = 0.20
    occlusion_occluder_min: float = 0.55
    direction_min_sep_m: float = 0.55
    direction_max_orthogonal_m: float = 0.55
    support_tol_m: float = 0.15
    max_questions: int = 320


@dataclass
class PromptConfig:
    max_objects_per_view: int = 14
    bbox_decimals: int = 0
    include_visibility: bool = True


@dataclass
class LLMConfig:
    backend: str = "mock"  # mock | ollama | openai
    model: str = "Qwen/Qwen2-VL-7B-Instruct"
    host: str = "http://127.0.0.1:11434"
    temperature: float = 0.0
    seed: int = 4207
    num_ctx: int = 16384
    timeout_s: int = 600
    vision: bool = False
    api_model: str = "gpt-4o-mini"
    mock_strategy: str = "oracle"
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    max_new_tokens: int = 256


@dataclass
class RunConfig:
    data_dir: str = "data"
    results_dir: str = "results"
    split: str = "all"  # all | train | val
    conditions: list[str] = field(
        default_factory=lambda: [
            "single_view",
            "direct_multi",
            "cot",
            "ours",
            "ours_no_hint",
            "ours_no_cot",
            "ours_no_abstain",
        ]
    )
    tasks: list[str] = field(default_factory=lambda: ["frame_shift", "occlusion", "affordance"])
    limit: int = 0
    resume: bool = True
    render_images: bool = True


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    views: ViewConfig = field(default_factory=ViewConfig)
    tasks: TaskConfig = field(default_factory=TaskConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            section = getattr(self, f.name)
            out[f.name] = {
                ff.name: getattr(section, ff.name)
                for ff in fields(section)  # type: ignore[arg-type]
            }
        return out


def _apply(section: Any, values: dict[str, Any]) -> None:
    for key, value in values.items():
        if hasattr(section, key):
            setattr(section, key, value)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path is None:
        path = DEFAULT_CONFIG
    path = Path(path)
    if not path.exists():
        return cfg
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for name in ("data", "views", "tasks", "prompt", "llm", "run"):
        if name in payload and isinstance(payload[name], dict):
            _apply(getattr(cfg, name), payload[name])
    return cfg


def resolve_data_dir(cfg: Config) -> Path:
    p = Path(cfg.run.data_dir)
    return p if p.is_absolute() else PROJECT_ROOT / p


def resolve_results_dir(cfg: Config) -> Path:
    p = Path(cfg.run.results_dir)
    return p if p.is_absolute() else PROJECT_ROOT / p
