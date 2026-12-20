import json

import numpy as np
import pandas as pd
import pytest

from labcore.config import load_yaml
from labcore.llm import BudgetExceeded, BudgetTracker, CachedModel, FunctionModel
from labcore.metrics import calibration_kl, category_distribution, ndcg_at_k, recall_at_k
from labcore.runner import JsonlStore, write_run_meta
from labcore.seeding import rng_for, stable_seed
from labcore.splits import LeakageError, TimeSplit, check_no_leakage, episode_split, global_time_split
from labcore.stats import (
    binom_two_sided_half,
    bootstrap_mean_ci,
    holm,
    mcnemar_exact,
    paired_bootstrap_diff_ci,
    paired_permutation_p,
)


def test_seeding_is_stable_and_independent():
    assert stable_seed("a", 1) == stable_seed("a", 1) != stable_seed("a", 2)
    assert rng_for("x").integers(0, 10**9) == rng_for("x").integers(0, 10**9)


def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train: {lr: 0.1, epochs: 3}\nname: a\n")
    c = load_yaml(p, ["train.lr=0.5", "extra.k=[1, 2]"])
    assert c["train"] == {"lr": 0.5, "epochs": 3} and c["extra"]["k"] == [1, 2]
    assert load_yaml(p, {"name": "b", "seed": None})["name"] == "b"


def test_global_time_split_has_no_leakage():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"user": rng.integers(0, 50, 2000), "ts": rng.uniform(0, 100, 2000)})
    s = global_time_split(df, "ts", 0.1, 0.2)
    assert s.train.ts.max() < s.t_val <= s.val.ts.min()
    assert s.val.ts.max() < s.t_test <= s.test.ts.min()
    assert len(s.train) + len(s.val) + len(s.test) == len(df)
    bad = TimeSplit(df, s.val, s.test, s.t_val, s.t_test)  # train holds future events
    with pytest.raises(LeakageError):
        check_no_leakage(bad, "ts")


def test_episode_split_disjoint():
    tr, te = episode_split(list(range(10)), 0.7)
    assert not set(tr) & set(te) and len(tr) == 7


def test_ranking_metrics():
    assert recall_at_k([1, 2, 3], {3, 9}, 3) == 0.5
    assert ndcg_at_k([9, 1], {9}, 2) == 1.0
    assert 0 < ndcg_at_k([1, 9], {9}, 2) < 1
    assert np.isnan(recall_at_k([1], set(), 1))


def test_calibration_kl_zero_when_matching():
    cats = {1: {"a": 1.0}, 2: {"b": 1.0}}
    h = category_distribution([1, 2], cats)
    assert calibration_kl(h, h) == pytest.approx(0.0, abs=1e-9)
    assert calibration_kl(h, category_distribution([1, 1], cats)) > 0.3


def test_stats():
    assert binom_two_sided_half(0, 5) == pytest.approx(0.0625)
    assert binom_two_sided_half(5, 10) == 1.0
    assert mcnemar_exact([1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0])[2] == pytest.approx(0.0625)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    m, lo, hi = bootstrap_mean_ci([0, 1] * 50)
    assert lo < m == 0.5 < hi
    d, lo, hi = paired_bootstrap_diff_ci([1] * 20, [0] * 20)
    assert d == lo == hi == 1.0
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    assert paired_permutation_p(x + 0.5, x) < 0.001
    assert paired_permutation_p(x + rng.normal(0, 1, 200) * 0, x) == 1.0
    assert paired_permutation_p(rng.normal(size=200), rng.normal(size=200)) > 0.01


def test_budget_and_cache(tmp_path):
    b = BudgetTracker(1.0)
    b.reserve(0.6)
    b.add(0.6)
    with pytest.raises(BudgetExceeded):
        b.reserve(0.5)
    calls = []
    inner = FunctionModel(lambda m, item, ctx: calls.append(1) or "ok", "f")
    cm = CachedModel(inner, tmp_path / "c.jsonl")
    msgs = [{"role": "user", "content": "hi"}]
    assert cm.generate(msgs, 5).text == "ok" and cm.generate(msgs, 5).cached and len(calls) == 1
    assert CachedModel(inner, tmp_path / "c.jsonl").generate(msgs, 5).cached  # persisted


def test_jsonl_store_resumes(tmp_path):
    s = JsonlStore(tmp_path / "r.jsonl", ("a", "b"))
    s.append({"a": 1, "b": "x", "v": np.float64(0.5)})
    s2 = JsonlStore(tmp_path / "r.jsonl", ("a", "b"))
    assert {"a": 1, "b": "x"} in s2 and {"a": 2, "b": "x"} not in s2
    meta = json.loads(write_run_meta(tmp_path, {"k": 1}).read_text())
    assert meta["config"] == {"k": 1} and "git_commit" in meta
