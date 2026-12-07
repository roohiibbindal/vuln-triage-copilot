"""API tests with a stub service (fast, no trained models needed)."""

import os

import pytest

os.environ["VT_SKIP_STARTUP_LOAD"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from api import main as api_main  # noqa: E402

DESC = "A stored cross-site scripting vulnerability in the comment form of Example CMS 3.1 allows attackers to inject script."


class StubRetriever:
    history = [1, 2, 3]


class StubService:
    catalog = {"CWE-79": object()}
    retriever = StubRetriever()
    llm = None
    default_model = "logreg"

    def available_models(self):
        return ["logreg"]

    def predict_cvss(self, description, model=None):
        if model not in (None, "logreg"):
            raise KeyError(f"model {model!r} not loaded")
        return {"model": "logreg", "vector": "CVSS:3.1/AV:N/AC:L/PR:L/UI:R/S:C/C:L/I:L/A:N", "base_score": 5.4,
                "severity": "MEDIUM"}

    def retrieve(self, description, top_k=5):
        return {"candidates": [{"cwe_id": "CWE-79"}][:top_k], "similar_cves": []}

    def triage(self, description, cve_id=None, model=None, generate=True):
        return {"cve_id": cve_id, "prediction": self.predict_cvss(description, model), "llm": None if not generate else {}}


@pytest.fixture()
def client():
    api_main.set_service(StubService())
    with TestClient(api_main.app) as c:
        yield c
    api_main.set_service(None)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["cvss_models"] == ["logreg"] and body["history_cves"] == 3


def test_predict_and_validation(client):
    assert client.post("/predict", json={"description": DESC}).json()["severity"] == "MEDIUM"
    assert client.post("/predict", json={"description": "too short"}).status_code == 422
    assert client.post("/predict", json={"description": DESC, "model": "gpt"}).status_code == 422


def test_unknown_but_valid_model_name_returns_400(client):
    r = client.post("/predict", json={"description": DESC, "model": "lightgbm"})
    assert r.status_code == 400


def test_triage_validates_cve_id(client):
    ok = client.post("/triage", json={"description": DESC, "cve_id": "CVE-2025-12345", "generate_report": False})
    assert ok.status_code == 200 and ok.json()["llm"] is None
    assert client.post("/triage", json={"description": DESC, "cve_id": "cve 12"}).status_code == 422


def test_cvss_score_endpoint(client):
    r = client.post("/cvss/score", json={"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"})
    assert r.json() == {"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", "base_score": 9.8, "severity": "CRITICAL"}
    assert client.post("/cvss/score", json={"vector": "nonsense"}).status_code == 422


def test_service_unavailable_without_models():
    api_main.set_service(None)
    with TestClient(api_main.app) as c:
        assert c.get("/health").status_code == 503
