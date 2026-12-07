"""CVSS v3.1 base metrics: vector parsing and the official base-score formula.

Spec: https://www.first.org/cvss/v3.1/specification-document (section 7 and Appendix A).
The models predict the eight base metrics separately; the score is then computed
with this formula rather than regressed directly, so every predicted score is a
valid, explainable CVSS vector.
"""

from __future__ import annotations

import itertools
import math
from typing import Mapping

import numpy as np

# Metric -> allowed values, in a fixed order used as class indices everywhere.
METRICS: dict[str, list[str]] = {
    "AV": ["N", "A", "L", "P"],
    "AC": ["L", "H"],
    "PR": ["N", "L", "H"],
    "UI": ["N", "R"],
    "S": ["U", "C"],
    "C": ["H", "L", "N"],
    "I": ["H", "L", "N"],
    "A": ["H", "L", "N"],
}
METRIC_NAMES = {
    "AV": "Attack Vector",
    "AC": "Attack Complexity",
    "PR": "Privileges Required",
    "UI": "User Interaction",
    "S": "Scope",
    "C": "Confidentiality",
    "I": "Integrity",
    "A": "Availability",
}
VALUE_NAMES = {
    "AV": {"N": "Network", "A": "Adjacent", "L": "Local", "P": "Physical"},
    "AC": {"L": "Low", "H": "High"},
    "PR": {"N": "None", "L": "Low", "H": "High"},
    "UI": {"N": "None", "R": "Required"},
    "S": {"U": "Unchanged", "C": "Changed"},
    "C": {"H": "High", "L": "Low", "N": "None"},
    "I": {"H": "High", "L": "Low", "N": "None"},
    "A": {"H": "High", "L": "Low", "N": "None"},
}
SEVERITIES = ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2}
_AC = {"L": 0.77, "H": 0.44}
_PR_U = {"N": 0.85, "L": 0.62, "H": 0.27}
_PR_C = {"N": 0.85, "L": 0.68, "H": 0.5}
_UI = {"N": 0.85, "R": 0.62}
_CIA = {"H": 0.56, "L": 0.22, "N": 0.0}


def parse_vector(vector: str) -> dict[str, str]:
    """'CVSS:3.1/AV:N/AC:L/...' -> {'AV': 'N', ...}. Raises ValueError on malformed input."""
    parts = vector.strip().split("/")
    if not parts or not parts[0].startswith("CVSS:3"):
        raise ValueError(f"not a CVSS v3 vector: {vector!r}")
    out = {}
    for p in parts[1:]:
        k, _, v = p.partition(":")
        if k in METRICS:
            if v not in METRICS[k]:
                raise ValueError(f"invalid value {v!r} for {k}")
            out[k] = v
    missing = set(METRICS) - set(out)
    if missing:
        raise ValueError(f"vector missing metrics {sorted(missing)}")
    return out


def to_vector(metrics: Mapping[str, str]) -> str:
    return "CVSS:3.1/" + "/".join(f"{k}:{metrics[k]}" for k in METRICS)


def roundup(x: float) -> float:
    """CVSS v3.1 Roundup (Appendix A), robust to floating point error."""
    i = int(round(x * 100000))
    if i % 10000 == 0:
        return i / 100000.0
    return (math.floor(i / 10000) + 1) / 10.0


def base_score(m: Mapping[str, str]) -> float:
    changed = m["S"] == "C"
    iss = 1 - (1 - _CIA[m["C"]]) * (1 - _CIA[m["I"]]) * (1 - _CIA[m["A"]])
    impact = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15 if changed else 6.42 * iss
    pr = (_PR_C if changed else _PR_U)[m["PR"]]
    exploitability = 8.22 * _AV[m["AV"]] * _AC[m["AC"]] * pr * _UI[m["UI"]]
    if impact <= 0:
        return 0.0
    if changed:
        return roundup(min(1.08 * (impact + exploitability), 10))
    return roundup(min(impact + exploitability, 10))


def severity(score: float) -> str:
    if score == 0:
        return "NONE"
    if score < 4.0:
        return "LOW"
    if score < 7.0:
        return "MEDIUM"
    if score < 9.0:
        return "HIGH"
    return "CRITICAL"


# Every possible base vector (4*2*3*2*2*3*3*3 = 2592) and its score, built once.
_ALL_COMBOS = list(itertools.product(*METRICS.values()))
_ALL_SCORES = np.array([base_score(dict(zip(METRICS, c))) for c in _ALL_COMBOS])
_ALL_INDEX = np.array(
    [[METRICS[k].index(v) for k, v in zip(METRICS, c)] for c in _ALL_COMBOS], dtype=np.int64
)
_ALL_SEVERITY_IDX = np.array([SEVERITIES.index(severity(s)) for s in _ALL_SCORES])


# All (C, I, A) index triples except (N, N, N), which gives a 0.0 score that published CVEs
# essentially never carry (see data_report.json: NONE severity share ~0).
_CIA_TRIPLES = np.array([t for t in itertools.product(range(3), repeat=3) if t != (2, 2, 2)])


def constrained_cia(pc: np.ndarray, pi: np.ndarray, pa: np.ndarray) -> np.ndarray:
    """Most probable (C, I, A) index triple per row, excluding the all-None triple.

    Independent per-metric argmax can output C:N/I:N/A:N (score 0, severity NONE) when each
    impact head is only mildly unsure; error analysis showed these as the worst test errors.
    Rows are (n, 3) probability arrays; returns (n, 3) int indices.
    """
    joint = pc[:, _CIA_TRIPLES[:, 0]] * pi[:, _CIA_TRIPLES[:, 1]] * pa[:, _CIA_TRIPLES[:, 2]]
    return _CIA_TRIPLES[joint.argmax(1)]


def score_distribution(probs: Mapping[str, np.ndarray], exclude_zero_impact: bool = True) -> dict[str, object]:
    """Propagate per-metric class probabilities through the CVSS formula.

    Assumes the eight metric predictions are independent (a simplification: real
    metrics are correlated, e.g. C/I/A). Returns the expected score and the
    probability of each severity band, enumerating all 2592 vectors exactly.
    With exclude_zero_impact the C:N/I:N/A:N vectors are removed and the rest renormalised.
    """
    joint = np.ones(len(_ALL_COMBOS))
    for j, k in enumerate(METRICS):
        joint *= np.asarray(probs[k])[_ALL_INDEX[:, j]]
    if exclude_zero_impact:
        joint = joint * (_ALL_SCORES > 0)
    joint /= joint.sum()
    band_mass = np.bincount(_ALL_SEVERITY_IDX, weights=joint, minlength=len(SEVERITIES))
    bands = {s: float(p) for s, p in zip(SEVERITIES, band_mass)}
    return {"expected_score": float((joint * _ALL_SCORES).sum()), "severity_probs": bands}
