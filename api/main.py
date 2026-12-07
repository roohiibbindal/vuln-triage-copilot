"""FastAPI service.  Run:  uvicorn api.main:app --host 127.0.0.1 --port 8000"""

from __future__ import annotations

import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.schemas import HealthOut, PredictIn, RetrieveIn, ScoreOut, TriageIn, VectorIn
from vulntriage.config import get_settings
from vulntriage.cvss import base_score, parse_vector, severity, to_vector
from vulntriage.inference.pipeline import TriageService
from vulntriage.logging_utils import get_logger

log = get_logger("api")
_service: TriageService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service
    if _service is None and os.getenv("VT_SKIP_STARTUP_LOAD") != "1":
        _service = TriageService(load_llm=os.getenv("VT_LLM_BACKEND", "") != "none")
    yield


app = FastAPI(title="Vulnerability Triage Copilot API", version="0.1.0", lifespan=lifespan,
              description="CVSS v3.1 prediction from CVE text, CWE retrieval and grounded LLM triage reports.")


def get_service() -> TriageService:
    if _service is None:
        raise HTTPException(503, "service not initialised (models missing?)")
    return _service


def set_service(service: TriageService | None) -> None:
    """Used by tests to inject a service instance."""
    global _service
    _service = service


@app.exception_handler(KeyError)
async def _key_error(_: Request, exc: KeyError):
    return JSONResponse(status_code=400, content={"detail": str(exc).strip("'\"")})


@app.get("/health", response_model=HealthOut)
def health(svc: TriageService = Depends(get_service)) -> HealthOut:
    return HealthOut(
        status="ok", cvss_models=svc.available_models(), default_model=svc.default_model,
        llm_backend=getattr(svc.llm, "name", None), llm_model=getattr(svc.llm, "model", None),
        cwe_entries=len(svc.catalog), history_cves=len(svc.retriever.history) if svc.retriever.history is not None else 0,
    )


@app.post("/predict")
def predict(body: PredictIn, svc: TriageService = Depends(get_service)) -> dict[str, Any]:
    return svc.predict_cvss(body.description, body.model)


@app.post("/retrieve")
def retrieve(body: RetrieveIn, svc: TriageService = Depends(get_service)) -> dict[str, Any]:
    return svc.retrieve(body.description, body.top_k)


@app.post("/triage")
def triage(body: TriageIn, svc: TriageService = Depends(get_service)) -> dict[str, Any]:
    return svc.triage(body.description, body.cve_id, body.model, body.generate_report)


@app.post("/cvss/score", response_model=ScoreOut)
def cvss_score(body: VectorIn) -> ScoreOut:
    try:
        m = parse_vector(body.vector)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    s = base_score(m)
    return ScoreOut(vector=to_vector(m), base_score=s, severity=severity(s))


@lru_cache(maxsize=1)
def _cve_table() -> pd.DataFrame:
    proc = get_settings().paths.processed_dir
    frames = [pd.read_parquet(proc / f"{n}.parquet") for n in ("val", "test", "monitor") if (proc / f"{n}.parquet").exists()]
    if not frames:
        return pd.DataFrame(columns=["cve_id"])
    return pd.concat(frames, ignore_index=True).set_index("cve_id")


@app.get("/cve/{cve_id}")
def cve_lookup(cve_id: str) -> dict[str, Any]:
    """Look up a CVE from the local held-out data (val/test/monitor windows) for demos and comparisons."""
    table = _cve_table()
    cve_id = cve_id.upper()
    if cve_id not in table.index:
        raise HTTPException(404, f"{cve_id} not in local held-out data")
    row = table.loc[cve_id]
    return {"cve_id": cve_id, "published": str(row["published"]), "description": row["description"],
            "nvd_vector": row["cvss31_vector"], "label_source": row["cvss31_source"],
            "base_score": None if pd.isna(row["base_score"]) else float(row["base_score"]),
            "severity": row["severity"], "cwe_ids": list(row["cwe_ids"]), "split": row["split"],
            "in_kev": bool(row["in_kev"])}


@app.get("/cve-samples")
def cve_samples(n: int = 12) -> list[dict[str, Any]]:
    table = _cve_table()
    sub = table[(table["split"] == "test") & table["has_vector"]]
    sub = pd.concat([sub[sub["in_kev"]].head(n // 3), sub[~sub["in_kev"]].sample(min(len(sub), n), random_state=1)])
    return [{"cve_id": i, "severity": r["severity"], "in_kev": bool(r["in_kev"]), "snippet": r["description"][:110]}
            for i, r in sub.head(n).iterrows()]


@app.get("/experiments")
def experiments() -> dict[str, Any]:
    res_dir = get_settings().paths.results_dir
    out = {}
    for p in sorted(res_dir.glob("*.json")):
        if not p.stem.endswith("_quick"):
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


@app.get("/monitoring")
def monitoring() -> dict[str, Any]:
    s = get_settings()
    drift_path = s.paths.results_dir / "drift_report.json"
    drift = json.loads(drift_path.read_text(encoding="utf-8")) if drift_path.exists() else None
    req_path = s.paths.logs_dir / "requests.jsonl"
    recs = []
    if req_path.exists():
        recs = [json.loads(line) for line in req_path.read_text(encoding="utf-8").splitlines()[-1000:] if line.strip()]
    live = None
    if recs:
        df = pd.DataFrame(recs)
        live = {
            "n_requests": len(df),
            "severity_counts": Counter(df["severity"]).most_common(),
            "generated_by": Counter(df["generated_by"].fillna("none")).most_common(),
            "latency_ms_p50": float(df["total_ms"].median()),
            "latency_ms_p95": float(df["total_ms"].quantile(0.95)),
            "mean_min_confidence": float(df["min_confidence"].mean()),
            "low_confidence_share": float((df["min_confidence"] < 0.5).mean()),
            "recent": recs[-15:],
        }
    return {"drift": drift, "live": live}
