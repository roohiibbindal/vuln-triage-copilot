import json

import pytest

from vulntriage.llm.backends import Generation
from vulntriage.llm.report import LLMReport, extract_json, generate_report, grounding_checks

DESC = "SQL injection in the login form of Acme Portal 2.3 allows remote attackers to read the database."
CANDS = [
    {"cwe_id": "CWE-89", "name": "SQL Injection", "description": "SQL commands built from input.",
     "mitigations": [{"phase": "Implementation", "text": "Use prepared statements with parameterized queries."}]},
    {"cwe_id": "CWE-20", "name": "Improper Input Validation", "description": "Input not validated.", "mitigations": []},
]
PRED = {"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N", "base_score": 7.5, "severity": "HIGH"}

VALID = {
    "summary": "SQL injection in Acme Portal login lets attackers read the database.",
    "affected_component": "Acme Portal login form",
    "attack_scenario": "A remote attacker sends crafted SQL in the username field.",
    "selected_cwe": "CWE-89",
    "cwe_rationale": "User input reaches an SQL query without neutralisation.",
    "recommended_actions": [
        {"action": "Upgrade Acme Portal to a fixed version.", "source": "CWE-89"},
        {"action": "Use prepared statements with parameterized queries.", "source": "CWE-89"},
    ],
}


class FakeBackend:
    name, model = "fake", "fake-model"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def generate(self, system, user, max_new_tokens):
        self.calls += 1
        return Generation(self.outputs.pop(0), 100, 50, 0.1, self.name, self.model)


def test_extract_json_handles_fences_and_trailing_commas():
    assert extract_json('```json\n{"a": 1,}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_valid_output_is_accepted_and_grounded():
    out = generate_report(FakeBackend([json.dumps(VALID)]), DESC, PRED, CANDS)
    assert out["generated_by"] == "llm"
    g = out["grounding"]
    assert g["selected_cwe_in_context"] and g["action_sources_in_context"] == 1.0
    assert g["component_grounded_in_description"]
    assert out["usage"]["completion_tokens"] == 50


def test_invalid_output_retries_then_falls_back():
    backend = FakeBackend(["not json", '{"summary": "x"}'])
    out = generate_report(backend, DESC, PRED, CANDS)
    assert backend.calls == 2
    assert out["generated_by"] == "template"
    assert len(out["errors"]) == 2
    assert out["report"]["selected_cwe"] == "CWE-89"


def test_repair_on_second_attempt():
    out = generate_report(FakeBackend(["garbage", json.dumps(VALID)]), DESC, PRED, CANDS)
    assert out["generated_by"] == "llm" and out["usage"]["attempts"] == 2


def test_hallucinated_cwe_is_flagged_not_hidden():
    bad = dict(VALID, selected_cwe="CWE-787",
               recommended_actions=[{"action": "Enable stack canaries everywhere.", "source": "CWE-787"}])
    g = grounding_checks(LLMReport.model_validate(bad), DESC, CANDS)
    assert not g["selected_cwe_in_context"]
    assert g["action_sources_in_context"] == 0.0


def test_no_backend_uses_template():
    out = generate_report(None, DESC, PRED, CANDS)
    assert out["generated_by"] == "template" and out["usage"]["attempts"] == 0


def test_coerce_repairs_types_but_not_missing_content():
    from vulntriage.llm.report import coerce

    fixed = coerce(dict(VALID, selected_cwe=["CWE-89"], recommended_actions=["Use parameterized queries."]), CANDS)
    rep = LLMReport.model_validate(fixed)
    assert rep.selected_cwe == "CWE-89" and rep.recommended_actions[0].source == "CWE-89"
    missing = {k: v for k, v in VALID.items() if k != "recommended_actions"}
    with pytest.raises(Exception):
        LLMReport.model_validate(coerce(missing, CANDS))
