import numpy as np
import pytest

from vulntriage.cvss import METRICS, base_score, parse_vector, roundup, score_distribution, severity, to_vector


@pytest.mark.parametrize(
    "vector,expected",
    [
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", 9.8),
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", 10.0),
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:H/I:H/A:H", 8.8),   # CVE-2023-4863 (NVD)
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N", 6.1),   # typical reflected XSS
        ("CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H", 7.8),   # local privilege escalation
        ("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H", 6.5),
        ("CVSS:3.1/AV:P/AC:H/PR:H/UI:R/S:U/C:L/I:N/A:N", 1.6),
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N", 0.0),
    ],
)
def test_base_score_matches_spec_examples(vector, expected):
    assert base_score(parse_vector(vector)) == expected


def test_roundup_handles_float_noise():
    assert roundup(4.0) == 4.0
    assert roundup(4.02) == 4.1
    assert roundup(4.000000001) == 4.0  # spec: avoid rounding up float representation error


def test_severity_bands():
    assert [severity(x) for x in (0, 0.1, 3.9, 4.0, 6.9, 7.0, 8.9, 9.0, 10)] == [
        "NONE", "LOW", "LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH", "CRITICAL", "CRITICAL"]


def test_parse_rejects_bad_vectors():
    with pytest.raises(ValueError):
        parse_vector("AV:N/AC:L")
    with pytest.raises(ValueError):
        parse_vector("CVSS:3.1/AV:X/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
    with pytest.raises(ValueError):
        parse_vector("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H")


def test_vector_roundtrip():
    v = "CVSS:3.1/AV:A/AC:H/PR:L/UI:R/S:C/C:L/I:H/A:N"
    assert to_vector(parse_vector(v)) == v


def test_score_distribution_one_hot_is_exact():
    m = parse_vector("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
    probs = {k: np.eye(len(METRICS[k]))[METRICS[k].index(m[k])] for k in METRICS}
    d = score_distribution(probs)
    assert d["expected_score"] == pytest.approx(9.8)
    assert d["severity_probs"]["CRITICAL"] == pytest.approx(1.0)


def test_score_distribution_sums_to_one():
    rng = np.random.default_rng(0)
    probs = {k: rng.dirichlet(np.ones(len(v))) for k, v in METRICS.items()}
    d = score_distribution(probs)
    assert sum(d["severity_probs"].values()) == pytest.approx(1.0)
    assert 0 <= d["expected_score"] <= 10


def test_constrained_cia_never_returns_all_none():
    from vulntriage.cvss import constrained_cia

    # Each head leans to N, so plain argmax would give C:N/I:N/A:N (score 0).
    pc = np.array([[0.30, 0.25, 0.45]])
    pi = np.array([[0.20, 0.35, 0.45]])
    pa = np.array([[0.40, 0.05, 0.55]])
    assert constrained_cia(pc, pi, pa).tolist() != [[2, 2, 2]]
    # A confident non-N prediction is left alone.
    assert constrained_cia(np.array([[0.9, 0.05, 0.05]]), pi, pa).tolist()[0][0] == 0
