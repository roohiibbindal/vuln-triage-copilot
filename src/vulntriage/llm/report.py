"""Grounded triage-report generation with schema validation and grounding checks.

Division of labour (deliberate):
  * The CVSS vector/score come from the trained classifier, never from the LLM.
  * Candidate CWEs and mitigation text come from retrieval.
  * The LLM only writes prose, extracts the affected component, picks one CWE
    from the supplied candidates and turns cited mitigations into actions.
Everything the LLM returns is parsed into a Pydantic model and checked against
the context it was given; unsupported citations are flagged, not silently kept.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from vulntriage.llm.backends import Generation, LLMBackend
from vulntriage.logging_utils import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are a vulnerability triage assistant. Use ONLY the facts in the CVE description and the "
    "context provided. Never invent product names, versions or CWE ids. Reply with a single JSON object "
    "and nothing else."
)

_WORD = re.compile(r"[a-z0-9]+")


class Action(BaseModel):
    action: str = Field(min_length=8, max_length=400)
    source: str = Field(description="CWE id the action is taken from, e.g. CWE-79")


class LLMReport(BaseModel):
    summary: str = Field(min_length=10, max_length=600)
    affected_component: str = Field(min_length=1, max_length=200)
    attack_scenario: str = Field(min_length=10, max_length=600)
    selected_cwe: str
    cwe_rationale: str = Field(min_length=5, max_length=600)
    recommended_actions: list[Action] = Field(min_length=1, max_length=5)

    @field_validator("selected_cwe")
    @classmethod
    def _cwe_format(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"CWE-\d+", v):
            raise ValueError("selected_cwe must look like CWE-<number>")
        return v


def build_context(candidates: list[dict[str, Any]], max_mitigations: int = 2) -> str:
    lines = []
    for c in candidates:
        lines.append(f"[{c['cwe_id']}] {c['name']}: {c['description'][:260]}")
        for m in c.get("mitigations", [])[:max_mitigations]:
            lines.append(f"  - mitigation ({c['cwe_id']}, {m['phase'] or 'General'}): {m['text'][:260]}")
    return "\n".join(lines)


def build_user_prompt(description: str, prediction: dict[str, Any], candidates: list[dict[str, Any]]) -> str:
    ids = ", ".join(c["cwe_id"] for c in candidates)
    first = candidates[0]["cwe_id"] if candidates else "CWE-20"
    # A filled-in skeleton works much better than a prose schema for 0.5B-1.5B models.
    skeleton = {
        "summary": "<1-2 sentences: what is vulnerable and the impact>",
        "affected_component": "<product, component or function named in the description>",
        "attack_scenario": "<how an attacker exploits it>",
        "selected_cwe": first,
        "cwe_rationale": "<why this CWE fits>",
        "recommended_actions": [
            {"action": "Upgrade <component> to a fixed version.", "source": first},
            {"action": "<a mitigation copied or adapted from the context>", "source": "<CWE id it came from>"},
        ],
    }
    return (
        f"CVE description:\n{description}\n\n"
        f"Predicted CVSS v3.1 (from a trained model): {prediction['vector']}, base score "
        f"{prediction['base_score']} ({prediction['severity']}).\n\n"
        f"Candidate weaknesses (MITRE CWE):\n{build_context(candidates)}\n\n"
        f"Fill in this JSON. selected_cwe must be ONE string from: {ids}. "
        "recommended_actions must have 2 to 4 items, each with an action and the CWE id it came from.\n"
        f"{json.dumps(skeleton, indent=1)}"
    )


def coerce(data: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Fix predictable shape slips of small models before strict validation.

    Only types are repaired (a one-element list -> string, a bare string action -> object).
    Missing content is never invented: a missing field still fails validation.
    """
    data = dict(data)
    sel = data.get("selected_cwe")
    if isinstance(sel, list) and sel:
        data["selected_cwe"] = str(sel[0])
    acts = data.get("recommended_actions")
    if isinstance(acts, list):
        fixed = []
        for a in acts:
            if isinstance(a, str):
                fixed.append({"action": a, "source": data.get("selected_cwe", "")})
            elif isinstance(a, dict):
                fixed.append({"action": a.get("action", ""), "source": str(a.get("source", data.get("selected_cwe", "")))})
        data["recommended_actions"] = fixed
    return data


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    blob = text[start : end + 1]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", blob))  # tolerate trailing commas


def _support(sentence: str, sources: list[str]) -> float:
    """Share of the sentence's content words that appear in the best-matching source text."""
    words = {w for w in _WORD.findall(sentence.lower()) if len(w) > 3}
    if not words:
        return 0.0
    best = 0.0
    for s in sources:
        sw = set(_WORD.findall(s.lower()))
        best = max(best, len(words & sw) / len(words))
    return best


def grounding_checks(report: LLMReport, description: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    cand_ids = {c["cwe_id"] for c in candidates}
    by_id = {c["cwe_id"]: c for c in candidates}
    action_checks = []
    for a in report.recommended_actions:
        src = a.source.strip().upper()
        mit_texts = [m["text"] for m in by_id.get(src, {}).get("mitigations", [])] + [description]
        action_checks.append({"source_in_context": src in cand_ids, "lexical_support": round(_support(a.action, mit_texts), 3)})
    component_in_text = any(
        w in description.lower() for w in _WORD.findall(report.affected_component.lower()) if len(w) > 2
    )
    return {
        "selected_cwe_in_context": report.selected_cwe in cand_ids,
        "action_sources_in_context": sum(c["source_in_context"] for c in action_checks) / len(action_checks),
        "mean_action_support": sum(c["lexical_support"] for c in action_checks) / len(action_checks),
        "component_grounded_in_description": component_in_text,
        "actions": action_checks,
    }


def fallback_report(description: str, candidates: list[dict[str, Any]]) -> LLMReport:
    """Deterministic report used when no LLM is configured or its output fails validation twice."""
    top = candidates[0]
    first_sentence = re.split(r"(?<=[.!?])\s", description, maxsplit=1)[0][:600]
    actions = [Action(action="Apply the vendor patch or upgrade to a fixed version of the affected component.", source=top["cwe_id"])]
    for m in top.get("mitigations", [])[:2]:
        actions.append(Action(action=m["text"][:400], source=top["cwe_id"]))
    return LLMReport(
        summary=first_sentence if len(first_sentence) >= 10 else description[:600],
        affected_component="See description",
        attack_scenario="Not generated (template fallback, no LLM output).",
        selected_cwe=top["cwe_id"],
        cwe_rationale=f"Highest-ranked retrieval candidate: {top['name']}.",
        recommended_actions=actions,
    )


def generate_report(backend: LLMBackend | None, description: str, prediction: dict[str, Any],
                    candidates: list[dict[str, Any]], max_new_tokens: int = 380) -> dict[str, Any]:
    """Returns {report, generated_by, attempts, grounding, usage, errors}."""
    errors: list[str] = []
    generations: list[Generation] = []
    if backend is not None and candidates:
        user = build_user_prompt(description, prediction, candidates)
        for attempt in range(2):
            gen = backend.generate(SYSTEM_PROMPT, user, max_new_tokens)
            generations.append(gen)
            try:
                report = LLMReport.model_validate(coerce(extract_json(gen.text), candidates))
                return _package(report, "llm", generations, errors, description, candidates)
            except (ValueError, ValidationError) as exc:
                msg = str(exc).splitlines()[0][:300]
                errors.append(f"attempt {attempt + 1}: {msg}")
                log.warning("LLM output invalid (%s)", msg)
                user = user + f"\n\nYour previous answer was invalid ({msg}). Return only the JSON object."
    if not candidates:
        errors.append("no retrieval candidates")
        raise ValueError("cannot build a report without CWE candidates")
    return _package(fallback_report(description, candidates), "template", generations, errors, description, candidates)


def _package(report, generated_by, generations, errors, description, candidates) -> dict[str, Any]:
    usage = {
        "attempts": len(generations),
        "prompt_tokens": sum(g.prompt_tokens for g in generations),
        "completion_tokens": sum(g.completion_tokens for g in generations),
        "seconds": round(sum(g.seconds for g in generations), 2),
        "backend": generations[0].backend if generations else None,
        "model": generations[0].model if generations else None,
    }
    return {
        "report": report.model_dump(),
        "generated_by": generated_by,
        "grounding": grounding_checks(report, description, candidates),
        "usage": usage,
        "errors": errors,
    }
