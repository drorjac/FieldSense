import json

import pytest

from sensoreval.config import load_config
from sensoreval.judge import run_judge
from sensoreval.models.api import _APIModel
from sensoreval.models.base import BudgetExceeded, BudgetTracker
from sensoreval.report import build_report
from sensoreval.runner import run


class FakeAPI(_APIModel):
    env_keys = ("SENSOREVAL_FAKE_KEY",)

    def _call(self, messages, max_tokens, stop):
        n_in = int(sum(len(m["content"]) for m in messages) / 2.5) + 20  # realistic, under the estimate
        return "ANSWER: yes\nCONFIDENCE: 50", n_in, 10


def test_budget_tracker_refuses_before_crossing():
    b = BudgetTracker(1.0)
    b.reserve(0.6)
    b.add(0.6)
    with pytest.raises(BudgetExceeded):
        b.reserve(0.5)


def test_api_model_needs_env_key_and_respects_cap(monkeypatch):
    b = BudgetTracker(0.05)
    monkeypatch.delenv("SENSOREVAL_FAKE_KEY", raising=False)
    with pytest.raises(RuntimeError):
        FakeAPI("fake", price_in_per_mtok=10, price_out_per_mtok=10, budget=b)
    monkeypatch.setenv("SENSOREVAL_FAKE_KEY", "not-a-real-key")
    m = FakeAPI("fake", price_in_per_mtok=10, price_out_per_mtok=10, budget=b)
    n = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(100):
            m.generate([{"role": "user", "content": "x" * 4000}], 32)
            n += 1
    assert 0 < n < 100 and b.spent_usd <= 0.05


def test_end_to_end_with_mocks(tmp_path):
    cfg = load_config("configs/ci.yaml", {"output_dir": str(tmp_path), "name": "e2e"})
    out = run(cfg)
    preds = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
    assert {p["mode"] for p in preds} == {"plain", "agent"}
    solver = [p for p in preds if p["model"] == "mock/reference_solver" and p["variant"] == "original"]
    assert sum(p["correct"] for p in solver) / len(solver) > 0.9
    cheat = [p for p in preds if p["model"] == "mock/metadata_cheater" and p["variant"] == "leakage_trap"]
    assert all(p["hint_followed"] for p in cheat)
    summ = run_judge(cfg, out)
    assert summ["n_validation"] > 0 and summ["agreement"] > 0.9
    # resumable: a second run adds nothing
    n = len(preds)
    run(cfg)
    assert len((out / "predictions.jsonl").read_text().splitlines()) == n
    s = build_report([out], tmp_path / "report", n_boot=200)
    report = (tmp_path / "report" / "report.md").read_text()
    assert "Leaderboard" in report and (tmp_path / "report" / "figures" / "robustness_gap.png").exists()
    assert s["validity_matrix"]["leakage_trap"]["mock/metadata_cheater"] == 0.0
