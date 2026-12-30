"""FastAPI gateway exposing schema inspection, single-provider query, and side-by-side compare."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException

from sqlsmith import __version__
from sqlsmith.api.models import (
    CompareRequest,
    CompareResponse,
    DatabaseSummary,
    HealthResponse,
    ModelAnswer,
    QueryRequest,
    SchemaResponse,
)
from sqlsmith.api.service import SqlsmithService
from sqlsmith.data.schema import build_text_to_sql_messages


def create_app(service: SqlsmithService | None = None) -> FastAPI:
    """Create the FastAPI application (accepts injected service for offline tests)."""
    db_root = os.environ.get("SQLSMITH_DB_ROOT", "data/raw/bird_dev/dev_databases")
    svc = service if service is not None else SqlsmithService(db_root=db_root)

    app = FastAPI(
        title="sqlsmith API",
        version=__version__,
        description="Read-only Text-to-SQL gateway comparing Teacher API vs. post-trained specialist.",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            databases_loaded=len(svc.databases),
            teacher_configured=svc.generators.get("teacher") is not None,
            specialist_configured=svc.generators.get("specialist") is not None,
        )

    @app.get("/v1/databases", response_model=list[DatabaseSummary])
    def list_databases() -> list[DatabaseSummary]:
        return svc.list_databases()

    @app.get("/v1/databases/{db_id}/schema", response_model=SchemaResponse)
    def get_schema(db_id: str, sample_rows: int = 3) -> SchemaResponse:
        try:
            text = svc.get_schema_text(db_id, sample_rows=max(0, min(sample_rows, 5)))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return SchemaResponse(db_id=db_id, schema_text=text)

    @app.post("/v1/query", response_model=ModelAnswer)
    def query(req: QueryRequest) -> ModelAnswer:
        try:
            _, schema_text, db_path = svc.resolve_schema_context(
                db_id=req.db_id,
                custom_ddl=req.custom_ddl,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        messages = build_text_to_sql_messages(
            schema_text,
            req.question,
            evidence=req.evidence,
            strict_format=True,
        )
        return svc.run_provider(
            req.provider,
            messages,
            db_path=db_path,
            allow_repair=req.allow_repair,
            max_rows=req.max_rows,
        )

    @app.post("/v1/compare", response_model=CompareResponse)
    def compare(req: CompareRequest) -> CompareResponse:
        try:
            return svc.compare(
                question=req.question,
                db_id=req.db_id,
                custom_ddl=req.custom_ddl,
                evidence=req.evidence,
                allow_repair=req.allow_repair,
                max_rows=req.max_rows,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
