"""End-to-end triage service used by the API: CVSS prediction -> CWE retrieval -> LLM report."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from vulntriage.config import Settings, get_settings
from vulntriage.cvss import (METRIC_NAMES, METRICS, VALUE_NAMES, base_score, constrained_cia, score_distribution,
                             severity, to_vector)
from vulntriage.data import cwe as cwe_mod
from vulntriage.data.kev import load_kev_ids
from vulntriage.logging_utils import get_logger

log = get_logger(__name__)

AVAILABLE_MODELS = ("logreg", "lightgbm", "transformer_frozen", "transformer_finetune", "ensemble")


def triage_priority(sev: str, in_kev: bool, conf: float) -> dict[str, str]:
    """Transparent rule, kept out of the LLM on purpose so it can be audited and tuned."""
    if in_kev:
        return {"priority": "P1", "reason": "Listed in CISA KEV: exploitation observed in the wild."}
    if sev == "CRITICAL":
        return {"priority": "P1", "reason": "Predicted critical severity."}
    if sev == "HIGH":
        return {"priority": "P2", "reason": "Predicted high severity."}
    if sev == "MEDIUM":
        return {"priority": "P3", "reason": "Predicted medium severity."}
    return {"priority": "P4", "reason": "Predicted low severity."} | (
        {"reason": "Predicted low severity (low model confidence: review manually)."} if conf < 0.5 else {}
    )


class TriageService:
    def __init__(self, settings: Settings | None = None, load_llm: bool = True, cvss_model: str = "ensemble"):
        self.s = settings or get_settings()
        p = self.s.paths
        self.models: dict[str, Any] = {}
        self._load_cvss_models(p.models_dir)
        if not self.models:
            raise RuntimeError("No trained CVSS model found in models/. Run the training scripts first.")
        self.default_model = cvss_model if cvss_model in self.available_models() else next(iter(self.models))
        self.catalog = cwe_mod.load_catalog(p.raw_dir)
        self.kev_ids = load_kev_ids(p.raw_dir)
        from vulntriage.rag.retriever import load_retriever

        rag = self.s.rag
        self.retriever = load_retriever(self.catalog, p.models_dir / "rag",
                                        reranker_model=rag["reranker_model"] if rag.get("use_rerank") else None,
                                        classifier_path=p.models_dir / "cwe_classifier.joblib")
        self.llm = None
        self._llm_lock = threading.Lock()
        if load_llm:
            from vulntriage.llm.backends import make_backend

            self.llm = make_backend(self.s.llm)
        self.request_log = p.logs_dir / "requests.jsonl"

    # ---- loading -------------------------------------------------------------------------------
    def _load_cvss_models(self, models_dir: Path) -> None:
        from vulntriage.models.classical import ClassicalCvssModel

        for name, file in (("logreg", "classical_logreg.joblib"), ("lightgbm", "classical_lightgbm.joblib")):
            if (models_dir / file).exists():
                self.models[name] = ClassicalCvssModel.load(models_dir / file)
        from vulntriage.models.transformer import TransformerPredictor

        for variant in ("finetune", "frozen"):
            d = models_dir / f"transformer_{variant}"
            if (d / "model.pt").exists():
                self.models[f"transformer_{variant}"] = TransformerPredictor(d)
        ens = models_dir / "ensemble.json"
        self.ensemble = json.loads(ens.read_text(encoding="utf-8")) if ens.exists() else {}
        log.info("loaded CVSS models: %s", list(self.models))

    def available_models(self) -> list[str]:
        names = list(self.models)
        if "logreg" in self.models and any(n.startswith("transformer") for n in self.models):
            names.append("ensemble")
        return names

    def _transformer_name(self) -> str | None:
        preferred = self.ensemble.get("transformer")
        if preferred in self.models:
            return preferred
        return next((n for n in ("transformer_finetune", "transformer_frozen") if n in self.models), None)

    # ---- prediction ----------------------------------------------------------------------------
    def predict_proba(self, texts: list[str], model: str | None = None) -> dict[str, np.ndarray]:
        model = model or self.default_model
        if model == "ensemble":
            a = self.models["logreg"].predict_proba(texts)
            b = self.models[self._transformer_name()].predict_proba(texts)
            w = float(self.ensemble.get("weight_logreg", 0.5))  # fitted on validation by compare_models.py
            return {k: w * a[k] + (1 - w) * b[k] for k in METRICS}
        if model not in self.models:
            raise KeyError(f"model {model!r} not loaded; available: {self.available_models()}")
        return self.models[model].predict_proba(texts)

    def predict_cvss(self, description: str, model: str | None = None) -> dict[str, Any]:
        model = model or self.default_model
        probs = {k: v[0] for k, v in self.predict_proba([description], model).items()}
        metrics = {}
        chosen = {}
        for k in METRICS:
            idx = int(np.argmax(probs[k]))
            chosen[k] = METRICS[k][idx]
            metrics[k] = {
                "name": METRIC_NAMES[k], "value": chosen[k], "value_name": VALUE_NAMES[k][chosen[k]],
                "confidence": round(float(probs[k][idx]), 4),
                "probabilities": {VALUE_NAMES[k][c]: round(float(p), 4) for c, p in zip(METRICS[k], probs[k])},
            }
        cia = constrained_cia(*(probs[k][None, :] for k in ("C", "I", "A")))[0]
        adjusted = []
        for j, k in enumerate(("C", "I", "A")):
            v = METRICS[k][cia[j]]
            if v != chosen[k]:
                adjusted.append(k)
                chosen[k] = v
                metrics[k].update(value=v, value_name=VALUE_NAMES[k][v], confidence=round(float(probs[k][cia[j]]), 4))
        score = base_score(chosen)
        dist = score_distribution(probs)
        explanation = {}
        if "logreg" in self.models:
            for k in ("AV", "PR", "UI", "C"):
                explanation[k] = [{"term": t, "weight": round(w, 4)} for t, w in self.models["logreg"].explain(description, k, 6)]
        return {
            "model": model,
            "vector": to_vector(chosen),
            "base_score": score,
            "severity": severity(score),
            "metrics": metrics,
            "min_confidence": round(min(m["confidence"] for m in metrics.values()), 4),
            "constrained_adjustment": adjusted,
            "expected_score": round(dist["expected_score"], 2),
            "severity_probabilities": {k: round(v, 4) for k, v in dist["severity_probs"].items()},
            "explanation_top_terms": explanation,
        }

    def retrieve(self, description: str, top_k: int | None = None, exclude_ids: set[str] | None = None) -> dict[str, Any]:
        cfg = dict(self.s.rag)
        if top_k:
            cfg["final_top_k"] = top_k
        hits, neighbours = self.retriever.retrieve(description, cfg, exclude_ids=exclude_ids)
        candidates = []
        for h in hits:
            e = self.catalog.get(h.cwe_id)
            candidates.append({
                "cwe_id": h.cwe_id, "name": h.name, "score": round(h.score, 5),
                "description": e.description if e else "", "abstraction": e.abstraction if e else "",
                "mitigations": e.mitigations[:3] if e else [],
                "url": f"https://cwe.mitre.org/data/definitions/{h.cwe_id.split('-')[1]}.html",
            })
        return {"candidates": candidates, "similar_cves": neighbours}

    def triage(self, description: str, cve_id: str | None = None, model: str | None = None,
               generate: bool = True) -> dict[str, Any]:
        t0 = time.time()
        pred = self.predict_cvss(description, model)
        t_pred = time.time() - t0
        ret = self.retrieve(description, exclude_ids={cve_id} if cve_id else None)
        t_ret = time.time() - t0 - t_pred
        in_kev = bool(cve_id and cve_id.upper() in self.kev_ids)
        result: dict[str, Any] = {
            "cve_id": cve_id, "prediction": pred, "retrieval": ret, "in_kev": in_kev,
            "triage": triage_priority(pred["severity"], in_kev, pred["min_confidence"]),
            "llm": None,
        }
        if generate:
            from vulntriage.llm.report import generate_report

            with self._llm_lock:  # one generation at a time: CPU-bound and memory-heavy
                result["llm"] = generate_report(self.llm, description, pred, ret["candidates"][:4],
                                                self.s.llm["max_new_tokens"])
        result["timings_ms"] = {"cvss": round(t_pred * 1000, 1), "retrieval": round(t_ret * 1000, 1),
                                "total": round((time.time() - t0) * 1000, 1)}
        self._log_request(description, result)
        return result

    def _log_request(self, description: str, result: dict[str, Any]) -> None:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "chars": len(description),
            "model": result["prediction"]["model"],
            "severity": result["prediction"]["severity"],
            "min_confidence": result["prediction"]["min_confidence"],
            "top_cwe": result["retrieval"]["candidates"][0]["cwe_id"] if result["retrieval"]["candidates"] else None,
            "generated_by": (result.get("llm") or {}).get("generated_by"),
            "total_ms": result["timings_ms"]["total"],
        }
        try:
            self.request_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.request_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError as exc:
            log.warning("could not write request log: %s", exc)
