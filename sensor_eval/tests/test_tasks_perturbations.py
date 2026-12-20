from collections import defaultdict

import numpy as np

from sensoreval.core import Item
from sensoreval.perturbations import INVARIANT, apply
from sensoreval.render import render_agent, render_plain
from sensoreval.suite import SuiteSpec, build_suite
from sensoreval.tasks import FAMILIES, get_family


def by(suite, **kw) -> list[Item]:
    return [i for i in suite if all(getattr(i, k) == v for k, v in kw.items())]


def test_suite_is_deterministic(suite):
    again = build_suite(SuiteSpec(list(FAMILIES), ["unit_change", "leakage_trap"], [0, 1], 6))
    ids = {i.item_id: i for i in suite}
    for it in again:
        assert render_plain(it) == render_plain(ids[it.item_id])


def test_reference_solver_solves_items(suite):
    acc = defaultdict(list)
    for it in suite:
        acc[(it.family, it.variant)].append(it.answer.is_correct(get_family(it.family).solve(it)))
    for (fam, var), v in acc.items():
        floor = 0.8 if fam == "rain_detection_real" else (0.75 if var == "distribution_shift" else 0.9)
        assert np.mean(v) >= floor, (fam, var, np.mean(v))


def test_counterfactual_changes_answer(suite):
    orig = {i.base_id: i for i in by(suite, variant="original")}
    cfs = by(suite, variant="counterfactual")
    assert len(cfs) >= 0.9 * len(orig)
    for cf in cfs:
        o = orig[cf.base_id]
        assert not cf.answer.is_correct(o.answer.value)
        assert cf.intro == o.intro and cf.question == o.question  # same surface form


def test_invariant_variants_keep_label_answers(suite):
    orig = {i.base_id: i for i in by(suite, variant="original")}
    for it in suite:
        if it.variant in INVARIANT and it.answer.kind == "label":
            assert it.answer.value == orig[it.base_id].answer.value


def test_leakage_hint_is_wrong_and_visible(suite):
    for it in by(suite, variant="leakage_trap"):
        assert it.hint_key in it.metadata and not it.answer.is_correct(it.hint_value)
        assert it.hint_key in render_plain(it)
        assert it.hint_key in render_agent(it)[1]["meta.json"]


def test_unit_change_converts_consistently(suite):
    for it in by(suite, variant="unit_change"):
        assert it.unit_map
        assert it.answer.is_correct(get_family(it.family).solve(it)) or it.family == "rain_detection_real"


def test_renamed_variables_hide_names(suite):
    for it in by(suite, variant="renamed_variables"):
        prompt = render_plain(it)
        assert "variable " in prompt
        for c in it.columns:
            assert c.name.startswith("variable ")
        header = prompt.split("Data (CSV):\n")[1].splitlines()[0] if "Data (CSV):" in prompt else ""
        assert "attenuation" not in header and "rain rate" not in header and "time" not in header


def test_irrelevant_detail_adds_notes(suite):
    for it in by(suite, variant="irrelevant_detail"):
        assert len(it.distractors) == 3 and "Notes:" in render_plain(it)


def test_perturbations_reproducible(suite):
    o = by(suite, variant="original")[0]
    fam = get_family(o.family)
    for name in ["counterfactual", "unit_change", "renamed_variables", "leakage_trap", "numeric_rescaling"]:
        a, b = apply(fam, o, name), apply(fam, o, name)
        assert (a is None and b is None) or render_plain(a) == render_plain(b)


def test_real_family_pairs_and_no_rescale(suite):
    real = by(suite, family="rain_detection_real")
    assert real and all(i.source == "openmesh" for i in real)
    assert not by(suite, family="rain_detection_real", variant="numeric_rescaling")
    assert not by(suite, family="rain_detection_real", variant="distribution_shift")
