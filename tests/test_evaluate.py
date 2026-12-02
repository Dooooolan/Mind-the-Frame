import json

from mvspatial.evaluate import aggregate, write_outputs

QUESTIONS = [
    {"qid": "q1", "task": "frame_shift", "split": "train", "answer": "A"},
    {"qid": "q2", "task": "occlusion", "split": "train", "answer": "B"},
]


def _row(qid, cond, correct, abstained=False):
    return {
        "qid": qid,
        "task": "frame_shift" if qid == "q1" else "occlusion",
        "condition": cond,
        "prediction": {"answer": "A", "correct": correct, "abstained": abstained, "invalid": False},
        "response": {"text": json.dumps({"answer": "A", "confidence": 0.9})},
    }


def test_aggregate_and_mcnemar(tmp_path):
    pred = tmp_path / "predictions"
    pred.mkdir()
    (pred / "ours.jsonl").write_text("\n".join(json.dumps(x) for x in [_row("q1", "ours", True), _row("q2", "ours", True)]))
    (pred / "direct_multi.jsonl").write_text("\n".join(json.dumps(x) for x in [_row("q1", "direct_multi", True), _row("q2", "direct_multi", False)]))
    result = aggregate(QUESTIONS, pred, ["ours", "direct_multi"], backend="mock")
    all_ours = next(r for r in result["table"] if r["condition"] == "ours" and r["task"] == "ALL")
    assert all_ours["accuracy"] == 1.0
    paired = next(p for p in result["paired_tests"] if p["baseline"] == "direct_multi")
    assert paired["n_paired"] == 2 and paired["baseline_correct_only"] == 0
    write_outputs(result, tmp_path / "metrics")
    assert (tmp_path / "metrics" / "table.md").exists()
