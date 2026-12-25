"""Corruptions do what they say, attacks stay in budget and find the known optimum."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")

import robustness as rb  # noqa: E402

CFG = rb.Config(n_train=256, n_test=200, epochs=1, seeds=(0,), hidden=8)


@pytest.fixture(scope="module")
def data():
    return rb.make_data(200, CFG, 1)


def test_power_law_inverts_clean_attenuation(data):
    x = rb.attenuate(data["rain"], CFG).astype(np.float32)
    np.testing.assert_allclose(rb.predict(rb.PowerLaw(CFG), x), data["y"], atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("kind", rb.NOISE_KINDS)
def test_noise_shapes_have_equal_power(kind):
    v = rb._unit_noise(kind, (20000, 48), np.random.default_rng(0))
    assert abs(v.mean()) < 0.02 and v.std() == pytest.approx(1, abs=0.05)


def test_quantization_error_is_at_most_half_a_step(data):
    x = rb.corrupt("quantization", 1.0, data, np.random.default_rng(0))
    assert np.abs(x - data["x"]).max() <= 0.5 + 1e-5
    assert max(len(np.unique(np.round(w - w[0], 3) % 1.0)) for w in x) <= 2   # on a 1 dB grid (0 or ~1)


def test_level_zero_changes_nothing(data):
    for kind in rb.LEVELS:
        np.testing.assert_array_equal(rb.corrupt(kind, 0, data, np.random.default_rng(0)), data["x"])


def test_wet_antenna_only_adds_loss(data):
    d = rb.corrupt("wet_antenna", 2.0, data, np.random.default_rng(0)) - data["x"]
    assert d.min() >= -1e-5 and d.max() <= 2.0 + 1e-5
    assert np.abs(d[data["rain"].max(1) == 0]).max() < 1e-5


@pytest.mark.parametrize("grid", [0.0, 0.1])
@pytest.mark.parametrize("goal", ["error", "hide"])
def test_pgd_stays_in_budget_and_never_helps_the_model(data, goal, grid):
    torch.manual_seed(0)
    model = rb.Gru(CFG).eval()
    x, y = torch.from_numpy(data["x"]), torch.from_numpy(data["y"])
    z = rb.pgd(model, x, y, 0.5, steps=5, goal=goal, grid_db=grid)
    assert (z - x).abs().max() <= 0.5 + 1e-4
    before, after = rb.predict(model, x), rb.predict(model, z)
    if goal == "hide":
        assert (after <= before + 1e-5).all()
    else:
        assert (np.abs(after - data["y"]) >= np.abs(before - data["y"]) - 1e-5).all()


def test_pgd_finds_the_exact_worst_case_of_the_power_law(data):
    x, y = torch.from_numpy(data["x"]), torch.from_numpy(data["y"])
    model = rb.PowerLaw(CFG)
    np.testing.assert_allclose(rb.predict(model, rb.pgd(model, x, y, 1.0, 20, "hide")),
                               rb.predict(model, x - 1.0), atol=1e-4)


def test_every_attack_reports_on_the_same_grid(data):
    x = torch.from_numpy(data["x"])
    for name in ("random", "lowered"):
        z = rb.simple_attack(name, x, 0.25, grid_db=0.1)
        assert (z - x).abs().max() <= 0.25 + 1e-4
        assert (z / 0.1 - torch.round(z / 0.1)).abs().max() < 1e-2


def test_saved_models_give_the_same_answers(data, tmp_path):
    models = {("hybrid", 0): rb.Hybrid(CFG).eval()}
    rb.save_models(models, tmp_path / "m.pt")
    again = rb.load_models(tmp_path / "m.pt", CFG)["hybrid", 0]
    np.testing.assert_array_equal(rb.predict(again, data["x"]), rb.predict(models["hybrid", 0], data["x"]))


def test_tables_run_end_to_end():
    models = rb.train_all(CFG, ("power law", "hybrid + augmentation"), log=lambda s: None)
    c = rb.corruption_table(models, CFG, {"gaussian": (0.5,), "missing": (0.5,)})
    a = rb.attack_table(models, CFG, eps=(0.5,), n=50, steps=2)
    assert len(c) == 6 and set(a.attack) >= {"random", "lowered", "PGD, hide rain"}
    assert np.isfinite(c.rmse).all() and np.isfinite(a.rmse).all()
