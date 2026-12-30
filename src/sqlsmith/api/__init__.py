"""FastAPI gateway and side-by-side comparison service for sqlsmith."""

from sqlsmith.api.app import create_app
from sqlsmith.api.service import SqlsmithService, discover_databases, validate_custom_ddl

__all__ = ["SqlsmithService", "create_app", "discover_databases", "validate_custom_ddl"]
