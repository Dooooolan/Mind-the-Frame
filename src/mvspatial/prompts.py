"""Prompt construction for the four main conditions and three ablations.

The four compared systems are *all* language models.  There is no rule-only
competitor.  The only difference between ``direct_multi`` and ``ours`` is the
viewpoint cue + spatial chain-of-thought + abstention module.

``ours`` is the viewpoint-aware variant: anchor, align, decide.
``ours_no_hint`` / ``ours_no_cot`` / ``ours_no_abstain`` are the controlled
ablations reported alongside the main results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Config
from .evidence import build_evidence, evidence_to_text

SYSTEM_PROMPT = (
    "You are a careful spatial-reasoning assistant. You answer multiple-choice "
    "questions about two photographs of the same indoor room. "
    "Return ONLY a JSON object with exactly these keys: "
    '{"answer": "<one option letter A-E>", "confidence": <number 0..1>, '
    '"reasoning": "<one or two sentences>"}. '
    "Do not output markdown fences or any other text."
)

SPATIAL_COT = (
    "Use the following spatial chain of thought.\n"
    "Step 1 — ANCHOR: pick an object that appears in both views and confirm the shared "
    "object id. Small objects may look different across views; use the label and the "
    "surrounding layout, not just the pixel box.\n"
    "Step 2 — ALIGN: rotate view 2 into view 1's frame using the camera cue. "
    "A clockwise camera turn moves scene content in the opposite direction in the image.\n"
    "Step 3 — DECIDE: compare the queried objects in the shared room frame and choose "
    "the option that follows. If the two views genuinely do not determine the answer, "
    "choose 'Cannot be determined' instead of guessing."
)


@dataclass
class PromptInput:
    system: str
    user: str
    images: list[str]
    evidence: dict[str, Any]
    condition: str


def build_prompt(question: dict[str, Any], condition: str, cfg: Config) -> PromptInput:
    evidence = build_evidence(question, condition, cfg)
    options = question.get("options", {})
    option_lines = "\n".join(f"{letter}. {text}" for letter, text in sorted(options.items()))
    vision = bool(cfg.llm.vision) or cfg.llm.backend in {"openai", "qwen_vl"}
    image_paths = _image_paths(question, condition, cfg) if vision else []
    image_note = ""
    if image_paths:
        image_note = (
            f"\n{len(image_paths)} annotated photograph(s) are attached. The overlays mark "
            "object ids (O<number>) that match the ids in the evidence.\n"
        )
    elif not vision:
        image_note = (
            "\nNo pixels are available to you. The structured evidence below is the "
            "textual description of what each view contains.\n"
        )

    if condition == "single_view":
        framing = (
            "You are shown ONE photograph of a room. The question asks about the room's "
            "fixed world frame. Use the compass heading printed on the image/evidence.\n"
        )
    elif condition in {"direct_multi", "cot"}:
        framing = (
            "You are shown TWO photographs of the same room from different viewpoints. "
            "No camera orientation metadata is provided for view 2; infer it from the images.\n"
        )
    else:
        framing = (
            "You are shown TWO photographs of the same room from different viewpoints. "
            + (
                "A viewpoint cue describes how the camera moved between them.\n"
                if condition != "ours_no_hint"
                else "No viewpoint cue is provided; infer the camera relationship yourself.\n"
            )
        )

    if condition == "cot":
        procedure = "Let's think step by step before answering. Show your reasoning in the 'reasoning' field."
    elif condition in {"ours", "ours_no_hint", "ours_no_abstain"}:
        procedure = SPATIAL_COT
        if condition == "ours_no_hint":
            procedure = procedure.replace(
                "rotate view 2 into view 1's frame using the camera cue",
                "infer the camera relationship from the visible layout before rotating view 2",
            )
    elif condition == "ours_no_cot":
        procedure = "Answer directly; no chain-of-thought is required."
    else:
        procedure = "Answer the question using the evidence."

    if not vision:
        framing = framing.replace("You are shown", "You are given structured observations from")

    if condition == "ours_no_abstain":
        procedure += (
            "\nDo NOT choose 'Cannot be determined'. Even if uncertain, pick the single "
            "most likely option."
        )

    user = (
        f"{framing}{image_note}\n"
        f"QUESTION:\n{question['question']}\n\n"
        f"OPTIONS:\n{option_lines}\n\n"
        f"STRUCTURED EVIDENCE:\n{evidence_to_text(evidence)}\n\n"
        f"{procedure}\n\n"
        "Final answer format: {\"answer\": \"A\", \"confidence\": 0.8, \"reasoning\": \"...\"}"
    )
    return PromptInput(
        system=SYSTEM_PROMPT,
        user=user,
        images=image_paths,
        evidence=evidence,
        condition=condition,
    )


def _image_paths(question: dict[str, Any], condition: str, cfg: Config) -> list[str]:
    keys = ["v1"] if condition == "single_view" else ["v1", "v2"]
    paths = []
    for key in keys:
        path = question.get("views", {}).get(key, {}).get("image")
        if path:
            paths.append(path)
    return paths


def condition_family(condition: str) -> str:
    """Group conditions for tables: main / ablation."""
    if condition in {"single_view", "direct_multi", "cot", "ours"}:
        return "main"
    return "ablation"
