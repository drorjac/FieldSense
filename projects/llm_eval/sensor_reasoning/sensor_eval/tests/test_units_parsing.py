import math

import pytest

from sensoreval.core import Answer, fmt
from sensoreval.parsing import parse_label, parse_number, parse_reply
from sensoreval.units import alternatives, convert, to_canonical


def test_convert_roundtrip():
    for unit in ["dB", "dB/km", "m", "min", "mm/h", "mm", "GHz"]:
        for alt in alternatives(unit):
            assert math.isclose(convert(convert(3.7, unit, alt), alt, unit), 3.7, rel_tol=1e-12)


def test_known_conversions():
    assert math.isclose(convert(1.0, "Np", "dB"), 8.685889638, rel_tol=1e-9)
    assert math.isclose(convert(2500, "m", "km"), 2.5)
    assert math.isclose(to_canonical(1.0, "in/h")[0], 25.4)
    with pytest.raises(ValueError):
        convert(1.0, "m", "dB")


@pytest.mark.parametrize("text,val", [("1.25", 1.25), ("-3e-2 dB", -0.03), ("1,234.5", 1234.5),
                                      ("2.1 × 10^-3", 2.1e-3), ("**0.87**", 0.87), ("alpha ≈ 0.9", 0.9)])
def test_parse_number(text, val):
    assert math.isclose(parse_number(text), val)


@pytest.mark.parametrize("text,choices,expected", [
    ("yes", ("yes", "no"), "yes"), ("No.", ("yes", "no"), "no"), ("**Yes**, a clear event", ("yes", "no"), "yes"),
    ("sensor fault", ("rain", "fault"), "fault"), ("Real rain", ("rain", "fault"), "rain"),
    ("rain or fault", ("rain", "fault"), None), ("maybe", ("yes", "no"), None)])
def test_parse_label(text, choices, expected):
    assert parse_label(text, choices) == expected


def test_parse_reply_takes_last_answer_and_confidence():
    a = Answer("number", 1.0, rel_tol=0.1)
    pred, conf = parse_reply("ANSWER: 3\nthinking...\nANSWER: 1.02\nCONFIDENCE: 70", a)
    assert pred == 1.02 and conf == 0.7
    assert parse_reply("no answer here", a) == (None, None)


def test_answer_tolerances():
    a = Answer("number", 2.0, rel_tol=0.1)
    assert a.is_correct(2.19) and not a.is_correct(2.21) and not a.is_correct(None) and not a.is_correct("x")
    b = Answer("number", 0.0, abs_tol=0.05)
    assert b.is_correct(0.04) and not b.is_correct(0.06)


def test_fmt():
    assert fmt(0.000123456) == "0.0001235" and fmt(1234567.0) == "1.235e6" and fmt(0) == "0"
