"""Pydantic request and response models for the sqlsmith FastAPI gateway."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ProviderName = Literal["teacher", "specialist"]


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    databases_loaded: int
    teacher_configured: bool
    specialist_configured: bool


class DatabaseSummary(BaseModel):
    db_id: str
    table_count: int
    tables: list[str]


class SchemaResponse(BaseModel):
    db_id: str
    schema_text: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    db_id: str | None = Field(default=None, description="Bundled database ID.")
    custom_ddl: str | None = Field(
        default=None,
        description="Optional CREATE TABLE DDL when not using a bundled SQLite DB.",
    )
    evidence: str = Field(default="", max_length=2000)
    provider: ProviderName = "specialist"
    allow_repair: bool = Field(
        default=False,
        description="Allow at most 1 execution-error repair pass (clearly labeled in response).",
    )
    max_rows: int = Field(default=100, ge=1, le=1000)


class ModelAnswer(BaseModel):
    provider: ProviderName
    model: str
    sql: str
    raw_output: str = ""
    status: str
    error: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    truncated: bool = False
    llm_latency_ms: float = 0.0
    sql_elapsed_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    estimated_usd_per_1k: float = 0.0
    repaired: bool = False
    attempts: int = 1


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    db_id: str | None = None
    custom_ddl: str | None = None
    evidence: str = Field(default="", max_length=2000)
    allow_repair: bool = False
    max_rows: int = Field(default=100, ge=1, le=1000)


class CompareResponse(BaseModel):
    db_id: str
    question: str
    evidence: str
    teacher: ModelAnswer
    specialist: ModelAnswer
    exact_result_match: bool | None = None
