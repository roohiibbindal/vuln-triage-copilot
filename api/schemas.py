"""Request/response models for the REST API."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

ModelName = Literal["logreg", "lightgbm", "transformer_frozen", "transformer_finetune", "ensemble"]


class DescriptionIn(BaseModel):
    description: str = Field(min_length=20, max_length=5000, examples=[
        "SQL injection in the login form of Acme Portal before 2.4.1 allows remote unauthenticated "
        "attackers to execute arbitrary SQL commands via the username parameter."
    ])

    @field_validator("description")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 20:
            raise ValueError("description must contain at least 20 non-space characters")
        return v


class PredictIn(DescriptionIn):
    model: Optional[ModelName] = None


class RetrieveIn(DescriptionIn):
    top_k: int = Field(5, ge=1, le=10)


class TriageIn(PredictIn):
    cve_id: Optional[str] = Field(None, pattern=r"^CVE-\d{4}-\d{4,}$")
    generate_report: bool = True


class VectorIn(BaseModel):
    vector: str = Field(examples=["CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"])


class ScoreOut(BaseModel):
    vector: str
    base_score: float
    severity: str


class HealthOut(BaseModel):
    status: str
    cvss_models: list[str]
    default_model: str
    llm_backend: Optional[str]
    llm_model: Optional[str]
    cwe_entries: int
    history_cves: int
