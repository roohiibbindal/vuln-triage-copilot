"""Integration tests against the real trained artifacts (run after the pipeline).

Skipped automatically when models/ is empty, e.g. in CI.  Run with:  pytest -m slow
"""

import os

import pytest

from vulntriage.config import get_settings

MODELS = get_settings().paths.models_dir
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (MODELS / "classical_logreg.joblib").exists() or not (MODELS / "rag" / "meta.json").exists(),
                       reason="trained artifacts not present"),
]

SQLI = ("SQL injection vulnerability in the login page of Acme HelpDesk 4.2 allows remote unauthenticated attackers "
        "to execute arbitrary SQL commands via the username parameter.")
LPE = ("A use-after-free in the kernel driver of ExampleOS allows a local authenticated user to escalate privileges "
       "to SYSTEM by sending crafted IOCTL requests.")


@pytest.fixture(scope="module")
def service():
    from vulntriage.inference.pipeline import TriageService

    return TriageService(load_llm=False)


def test_end_to_end_triage_without_llm(service):
    out = service.triage(SQLI, generate=True)
    p = out["prediction"]
    assert p["vector"].startswith("CVSS:3.1/") and 0 <= p["base_score"] <= 10
    assert p["metrics"]["AV"]["value"] == "N"          # "remote" -> network
    assert p["metrics"]["PR"]["value"] == "N"          # "unauthenticated" -> no privileges
    assert any(c["cwe_id"] == "CWE-89" for c in out["retrieval"]["candidates"][:3])
    assert out["llm"]["generated_by"] == "template"    # no LLM loaded -> deterministic fallback
    assert sum(p["severity_probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_local_privilege_escalation_is_local(service):
    p = service.predict_cvss(LPE, "logreg")
    assert p["metrics"]["AV"]["value"] == "L"
    assert p["metrics"]["PR"]["value"] == "L"


def test_every_loaded_model_predicts(service):
    for m in service.available_models():
        assert service.predict_cvss(SQLI, m)["model"] == m


def test_api_with_real_service(service):
    os.environ["VT_SKIP_STARTUP_LOAD"] = "1"
    from fastapi.testclient import TestClient

    from api import main as api_main

    api_main.set_service(service)
    with TestClient(api_main.app) as c:
        r = c.post("/triage", json={"description": SQLI, "generate_report": False})
        assert r.status_code == 200
        assert r.json()["retrieval"]["candidates"]
        assert c.get("/monitoring").status_code == 200
    api_main.set_service(None)
