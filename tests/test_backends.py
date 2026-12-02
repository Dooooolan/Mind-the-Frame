from pathlib import Path

from mvspatial.config import load_config
from mvspatial.llm import build_backend

ROOT = Path(__file__).resolve().parents[1]


def test_qwen2vl_config_and_lazy_backend():
    cfg = load_config(ROOT / "configs" / "qwen2vl.yaml")
    assert cfg.llm.backend == "qwen_vl"
    assert cfg.llm.vision is True
    assert Path(cfg.llm.model).name == "Qwen2-VL-7B-Instruct"
    backend = build_backend(cfg)
    assert backend.name == "qwen_vl"
    assert backend.supports_vision is True
    # Lazy: constructing the backend must not load torch or the model.
    assert getattr(backend, "_model", None) is None


def test_ollama_backend_is_text_only():
    cfg = load_config()
    cfg.llm.backend = "ollama"
    cfg.llm.model = "qwen2.5:7b"
    backend = build_backend(cfg)
    assert backend.supports_vision is False
