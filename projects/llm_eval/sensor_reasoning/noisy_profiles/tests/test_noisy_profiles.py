import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labcore.splits import LeakageError, TimeSplit, check_no_leakage
from noisy_profiles.cli import main as cli_main
from noisy_profiles.corrupt import Corruption, apply
from noisy_profiles.data import Dataset
from noisy_profiles.evaluate import build_eval, rank, run, split_for
from noisy_profiles.models.base import Context
from noisy_profiles.models.bpr import BPRMF
from noisy_profiles.models.popularity import Popularity
from noisy_profiles.models.sasrec import SASRec
from noisy_profiles.models.text import WEIGHTINGS, TextProfile, item_embeddings, profile
from noisy_profiles.synth import SynthConfig, generate, true_profile_at

SMALL = SynthConfig(n_users=300, n_items=120, n_topics=6, seed=0)


@pytest.fixture(scope="module")
def ds() -> Dataset:
    return generate(SMALL)


def test_synth_is_deterministic_and_noisy(ds):
    again = generate(SMALL)
    pd.testing.assert_frame_equal(ds.events, again.events)
    noise = 1 - ds.events.genuine.mean()
    assert 0.08 < noise < 0.25
    g, n = ds.events[ds.events.genuine].signal.mean(), ds.events[~ds.events.genuine].signal.mean()
    assert g > n  # the signal is informative about noise, but only partly
    assert (ds.events.ts >= ds.items.released.to_numpy()[ds.events.item]).all()  # no clicks before release
    assert true_profile_at(ds, 0).shape == (SMALL.n_users, SMALL.n_topics)


def test_time_split_has_no_leakage(ds):
    sp = split_for(ds, {})
    check_no_leakage(sp, "ts")
    with pytest.raises(LeakageError):
        check_no_leakage(TimeSplit(ds.events, sp.val, sp.test, sp.t_val, sp.t_test), "ts")


def test_eval_set_targets_exclude_history_and_noise(ds):
    sp = split_for(ds, {})
    es = build_eval(ds, sp.t_val, sp.t_test)
    win = ds.events[(ds.events.ts >= sp.t_val) & (ds.events.ts < sp.t_test)]
    for u, tg, h in zip(es.users, es.targets, es.hist_items, strict=True):
        assert not tg & set(h.tolist())
        genuine = set(win[(win.user == u) & win.genuine].item)
        assert tg <= genuine
    assert (es.ctx.events.ts < sp.t_val).all()
    top = rank(Popularity(), es, 10)
    for r, h in enumerate(es.hist_items):
        assert not set(top[r].tolist()) & set(h.tolist())  # history never recommended


def test_profile_weightings(ds):
    emb = item_embeddings(ds, 16)
    h = ds.events[ds.events.user == ds.events.user.mode()[0]]
    t = float(h.ts.max()) + 1
    for w in WEIGHTINGS:
        p, wts = profile(h, emb, t, w)
        assert np.isclose(np.linalg.norm(p), 1.0) and len(wts) == len(h)
    _, w_dec = profile(h, emb, t, "decay", half_life=1.0)
    assert w_dec[np.argmax(h.ts.to_numpy())] == w_dec.max()  # newest event weighs most
    assert np.allclose(profile(h.iloc[0:0], emb, t)[0], 0)


def test_sasrec_learns_a_deterministic_sequence():
    rng = np.random.default_rng(0)
    rows = []
    for u in range(200):
        start, length = int(rng.integers(0, 30)), int(rng.integers(5, 12))
        rows += [(u, (start + j) % 40, float(j) + u * 1e-4, 1.0) for j in range(length)]
    ev = pd.DataFrame(rows, columns=["user", "item", "ts", "signal"])
    items = pd.DataFrame({"text": ["x"] * 40, "cats": [{"a": 1.0}] * 40, "released": [0.0] * 40})
    d = Dataset("seq", ev, items, 200, 40)
    m = SASRec(epochs=6, steps_per_epoch=50, dropout=0.1, maxlen=16)
    m.fit(d, d.events, None)
    s = m.score(np.arange(200), Context.build(d, d.events, 1e9))
    last = d.events.groupby("user").item.last()
    acc = np.mean([s[u].argmax() == (last[u] + 1) % 40 for u in range(200)])
    assert acc > 0.9


def test_bpr_and_text_beat_chance(ds):
    sp = split_for(ds, {})
    es = build_eval(ds, sp.t_val, sp.t_test)
    train = ds.events[ds.events.ts < sp.t_val]
    for m in (BPRMF(epochs=5), TextProfile()):
        m.fit(ds, train, None)
        top = rank(m, es, 20)
        hits = np.mean([len(set(t.tolist()) & g) > 0 for t, g in zip(top, es.targets, strict=True)])
        assert hits > 20 / SMALL.n_items  # better than a random top-20


def test_corruptions(ds):
    sp = split_for(ds, {})
    noisy, tg = apply(ds, Corruption("noise", 0.2), sp.t_test)
    assert len(noisy.events) - len(ds.events) == round(0.2 * (ds.events.ts < sp.t_test).sum()) and tg == []
    assert noisy.events[noisy.events.ts >= sp.t_test].shape[0] == ds.events[ds.events.ts >= sp.t_test].shape[0]
    ev = noisy.events
    assert (ev.ts >= ev.item.map(ds.items.released) - 1e-9).all()  # injected clicks respect release dates
    shill, targets = apply(ds, Corruption("shilling", 0.05, n_targets=3, n_filler=5), sp.t_test)
    fake = shill.events[shill.events.fake]
    assert len(targets) == 3 and fake.user.min() >= ds.n_users and shill.n_users > ds.n_users
    assert set(targets) <= set(fake.item) and (fake.ts < sp.t_test).all()


def test_end_to_end_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = {"name": "t", "output_dir": "runs", "val_users": 100, "bpr": {"epochs": 1},
           "sasrec": {"epochs": 1, "steps_per_epoch": 3, "maxlen": 10},
           "runs": [{"source": "synthetic", "seed": 0, "n_users": 250, "n_items": 100, "n_topics": 5,
                     "corruptions": ["none", "shilling_0.05"]}]}
    (tmp_path / "c.yaml").write_text(json.dumps(cfg))
    cli_main(["eval", "-c", "c.yaml"])
    n = len((tmp_path / "runs/t/users.jsonl").read_text().splitlines())
    cli_main(["eval", "-c", "c.yaml"])  # resume: nothing re-run
    assert len((tmp_path / "runs/t/users.jsonl").read_text().splitlines()) == n
    cli_main(["report", "runs/t", "-o", "rep", "--n-boot", "50"])
    text = (tmp_path / "rep/report.md").read_text()
    assert "Robustness" in text and "Profile recovery" in text
    assert Path(tmp_path / "rep/figures/ndcg_clean.png").exists()


def test_run_rejects_nothing_silently(ds, tmp_path):
    run({"val_users": 50, "bpr": {"epochs": 1}, "sasrec": {"epochs": 1, "steps_per_epoch": 2, "maxlen": 8}},
        ds, tmp_path, Corruption(), split_for(ds, {}))
    recs = [json.loads(line) for line in (tmp_path / "users.jsonl").read_text().splitlines()]
    assert {r["model"] for r in recs} >= {"pop", "bpr_mf", "sasrec", "text_robust", "hybrid_sasrec+text"}
    assert all(0 <= r["ndcg@10"] <= 1 for r in recs)
