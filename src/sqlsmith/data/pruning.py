"""Graceful, FK-preserving schema pruning to fit prompt token budgets without truncation."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

from sqlsmith.data.profile import make_default_token_counter
from sqlsmith.data.schema import (
    DatabaseSchema,
    TableSchema,
    build_text_to_sql_messages,
    render_schema_prompt,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class PrunedSchemaResult:
    """Rendered schema fitted to a token budget along with pruning metadata."""

    schema_text: str
    prompt_tokens: int
    prune_stage: str
    kept_tables: tuple[str, ...]
    dropped_tables: tuple[str, ...]


def _stem_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("es") and tok[-3] in ("s", "x", "z", "h"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _split_identifier_words(text: str) -> set[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text.replace("_", " "))
    return {_stem_token(tok) for tok in _TOKEN_RE.findall(spaced.lower()) if len(tok) >= 2}


def _table_relevance_score(table: TableSchema, query_words: set[str]) -> float:
    table_words = _split_identifier_words(table.name)
    col_words: set[str] = set()
    for col in table.columns:
        col_words.update(_split_identifier_words(col))
    table_hits = len(table_words & query_words)
    col_hits = len(col_words & query_words)
    # Table-name matches weigh higher than incidental column hits.
    return table_hits * 3.0 + col_hits * 1.0


def _build_fk_adjacency(schema: DatabaseSchema) -> dict[str, set[str]]:
    known = {t.name.lower(): t.name for t in schema.tables}
    adj: dict[str, set[str]] = defaultdict(set)
    for table in schema.tables:
        for fk in table.foreign_keys:
            if "->" not in fk:
                continue
            target_part = fk.split("->", 1)[1].strip()
            target_table_raw = target_part.split(".", 1)[0].strip().lower()
            target_table = known.get(target_table_raw)
            if target_table and target_table != table.name:
                adj[table.name].add(target_table)
                adj[target_table].add(table.name)
    return adj


def _estimate_messages_tokens(
    schema_text: str,
    question: str,
    evidence: str,
    count_fn: Callable[[str], int],
    *,
    strict_format: bool = True,
) -> int:
    msgs = build_text_to_sql_messages(
        schema_text,
        question,
        evidence=evidence,
        strict_format=strict_format,
    )
    return count_fn(msgs[0]["content"] + "\n" + msgs[1]["content"])


def _select_tables_with_fk_closure(
    schema: DatabaseSchema,
    question: str,
    evidence: str,
    *,
    max_tables: int,
) -> tuple[TableSchema, ...]:
    query_words = _split_identifier_words(f"{question} {evidence}")
    scored = sorted(
        schema.tables,
        key=lambda t: (-_table_relevance_score(t, query_words), t.name),
    )
    adj = _build_fk_adjacency(schema)

    seeds = [t.name for t in scored if _table_relevance_score(t, query_words) > 0]
    if not seeds:
        seeds = [t.name for t in scored[:max_tables]]

    kept: list[str] = []
    seen: set[str] = set()
    queue: deque[str] = deque()

    for name in seeds:
        if len(kept) >= max_tables:
            break
        if name not in seen:
            seen.add(name)
            kept.append(name)
            queue.append(name)

    # Expand 1-hop FK neighbors before falling back to lower-scored tables.
    while queue and len(kept) < max_tables:
        current = queue.popleft()
        for neighbor in sorted(adj.get(current, ())):
            if len(kept) >= max_tables:
                break
            if neighbor not in seen:
                seen.add(neighbor)
                kept.append(neighbor)

    for table in scored:
        if len(kept) >= max_tables:
            break
        if table.name not in seen:
            seen.add(table.name)
            kept.append(table.name)

    by_name = {t.name: t for t in schema.tables}
    return tuple(by_name[name] for name in sorted(kept))


def _trim_sample_rows(schema: DatabaseSchema, limit: int) -> DatabaseSchema:
    trimmed = tuple(
        TableSchema(
            name=t.name,
            ddl=t.ddl,
            columns=t.columns,
            foreign_keys=t.foreign_keys,
            sample_rows=t.sample_rows[:limit],
            descriptions=t.descriptions,
        )
        for t in schema.tables
    )
    return DatabaseSchema(db_id=schema.db_id, db_path=schema.db_path, tables=trimmed)


def fit_schema_to_budget(
    schema: DatabaseSchema,
    question: str,
    *,
    evidence: str = "",
    max_prompt_tokens: int = 3584,
    strict_format: bool = True,
    include_descriptions: bool = False,
    count_fn: Callable[[str], int] | None = None,
) -> PrunedSchemaResult:
    """Fit a database schema prompt into ``max_prompt_tokens`` without mid-DDL truncation.

    Graceful cascade:
      1. ``full`` — full DDL + FKs + all extracted sample rows.
      2. ``sample_1`` — reduce sample rows to 1 per table.
      3. ``ddl_only`` — drop sample rows, retain all tables & FKs.
      4. ``fk_table_pruned`` — retain highest-relevance tables + 1-hop FK closure.
    """
    if max_prompt_tokens <= 0:
        raise ValueError("max_prompt_tokens must be positive.")

    if count_fn is None:
        _, count_fn = make_default_token_counter()

    all_names = tuple(t.name for t in schema.tables)

    candidates: list[tuple[str, DatabaseSchema, bool]] = [
        ("full", schema, True),
        ("sample_1", _trim_sample_rows(schema, 1), True),
        ("ddl_only", _trim_sample_rows(schema, 0), False),
    ]
    for stage, candidate_schema, show_samples in candidates:
        rendered = render_schema_prompt(
            candidate_schema,
            include_sample_rows=show_samples,
            include_descriptions=include_descriptions and stage == "full",
        )
        n_tok = _estimate_messages_tokens(
            rendered,
            question,
            evidence,
            count_fn,
            strict_format=strict_format,
        )
        if n_tok <= max_prompt_tokens:
            return PrunedSchemaResult(
                schema_text=rendered,
                prompt_tokens=n_tok,
                prune_stage=stage,
                kept_tables=all_names,
                dropped_tables=(),
            )

    # Last resort: DDL-only table pruning with 1-hop FK closure.
    ddl_only_schema = _trim_sample_rows(schema, 0)
    best_result: PrunedSchemaResult | None = None
    for k in range(len(ddl_only_schema.tables) - 1, 0, -1):
        kept_tables = _select_tables_with_fk_closure(
            ddl_only_schema,
            question,
            evidence,
            max_tables=k,
        )
        kept_set = {t.name for t in kept_tables}
        # Only render FKs whose endpoints remain in the pruned schema.
        filtered_tables = tuple(
            TableSchema(
                name=t.name,
                ddl=t.ddl,
                columns=t.columns,
                foreign_keys=tuple(
                    fk
                    for fk in t.foreign_keys
                    if "->" in fk and fk.split("->", 1)[1].strip().split(".", 1)[0] in kept_set
                ),
                sample_rows=(),
                descriptions=t.descriptions,
            )
            for t in kept_tables
        )
        sub_schema = DatabaseSchema(
            db_id=schema.db_id,
            db_path=schema.db_path,
            tables=filtered_tables,
        )
        rendered = render_schema_prompt(
            sub_schema,
            include_sample_rows=False,
            include_descriptions=False,
        )
        n_tok = _estimate_messages_tokens(
            rendered,
            question,
            evidence,
            count_fn,
            strict_format=strict_format,
        )
        kept_names = tuple(t.name for t in filtered_tables)
        dropped_names = tuple(name for name in all_names if name not in kept_set)
        best_result = PrunedSchemaResult(
            schema_text=rendered,
            prompt_tokens=n_tok,
            prune_stage="fk_table_pruned",
            kept_tables=kept_names,
            dropped_tables=dropped_names,
        )
        if n_tok <= max_prompt_tokens:
            return best_result

    assert best_result is not None
    return best_result
