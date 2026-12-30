"""BIRD benchmark loading and safe archive download utilities."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BIRD_DEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
BIRD_MINIDEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
BIRD_TRAIN_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"


@dataclass(frozen=True, slots=True)
class BirdExample:
    """Single normalized Text-to-SQL example from BIRD (or Spider-compatible JSON)."""

    question_id: str
    db_id: str
    question: str
    evidence: str
    sql: str
    difficulty: str = "unknown"
    db_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BirdExample:
        return cls(
            question_id=str(data["question_id"]),
            db_id=str(data["db_id"]),
            question=str(data["question"]),
            evidence=str(data.get("evidence") or ""),
            sql=str(data["sql"]),
            difficulty=str(data.get("difficulty") or "unknown"),
            db_path=str(data.get("db_path") or ""),
        )


def find_sqlite_db(db_root: str | Path, db_id: str) -> Path | None:
    """Locate ``{db_id}.sqlite`` inside standard BIRD database directory layouts."""
    root = Path(db_root)
    candidates = [
        root / db_id / f"{db_id}.sqlite",
        root / f"{db_id}.sqlite",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_bird_split(
    json_path: str | Path,
    db_root: str | Path | None = None,
    *,
    require_db: bool = True,
) -> list[BirdExample]:
    """Load BIRD train/dev JSON records and attach resolved SQLite DB paths."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list in {json_path}, got {type(raw).__name__}.")

    examples: list[BirdExample] = []
    for idx, item in enumerate(raw):
        db_id = str(item["db_id"])
        qid = str(item.get("question_id", idx))
        sql = str(item.get("SQL") or item.get("sql") or item.get("query") or "").strip()
        question = str(item.get("question") or "").strip()
        evidence = str(item.get("evidence") or "").strip()
        difficulty = str(item.get("difficulty") or "unknown").strip().lower()

        resolved_db = ""
        if db_root is not None:
            found = find_sqlite_db(db_root, db_id)
            if found is None and require_db:
                raise FileNotFoundError(
                    f"Missing SQLite database for db_id={db_id!r} under {db_root}"
                )
            if found is not None:
                resolved_db = str(found.resolve())

        examples.append(
            BirdExample(
                question_id=qid,
                db_id=db_id,
                question=question,
                evidence=evidence,
                sql=sql,
                difficulty=difficulty,
                db_path=resolved_db,
            )
        )
    return examples


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive while blocking path-traversal (zip-slip) entries."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip entry detected: {member.filename!r}")
        zf.extractall(dest_resolved)


def download_and_extract_zip(
    url: str,
    dest_dir: str | Path,
    *,
    zip_filename: str | None = None,
    keep_zip: bool = False,
    extract_nested_db_zips: bool = True,
) -> Path:
    """Stream-download a zip archive and extract it safely (including nested DB zips)."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    archive_name = zip_filename or url.rstrip("/").split("/")[-1]
    zip_path = dest / archive_name

    if not zip_path.is_file():
        req = urllib.request.Request(url, headers={"User-Agent": "sqlsmith/0.1"})
        with urllib.request.urlopen(req) as resp, zip_path.open("wb") as fh:
            while chunk := resp.read(1024 * 1024):
                fh.write(chunk)

    _safe_extract_zip(zip_path, dest)
    if not keep_zip and zip_path.is_file():
        zip_path.unlink()

    if extract_nested_db_zips:
        for nested in sorted(dest.rglob("*.zip")):
            if "database" in nested.name.lower():
                _safe_extract_zip(nested, nested.parent)
                if not keep_zip:
                    nested.unlink()

    return dest
