"""Streamlit side-by-side demo comparing Teacher API vs. sqlsmith specialist."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.environ.get("SQLSMITH_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="sqlsmith — Side-by-Side Text-to-SQL", page_icon="🛠️", layout="wide")
st.title("sqlsmith — Verifiable Text-to-SQL Comparison")
st.caption(
    "Compare a frontier Teacher API against your post-trained Qwen2.5-Coder-7B specialist "
    "with read-only SQLite execution, latency telemetry, and unit-cost estimates."
)


def _fetch_json(url: str) -> Any | None:
    try:
        resp = httpx.get(url, timeout=10.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def _render_answer(title: str, ans: dict[str, Any]) -> None:
    st.subheader(title)
    status = str(ans.get("status", "unknown"))
    model = str(ans.get("model", "—"))
    repaired = bool(ans.get("repaired"))
    attempts = int(ans.get("attempts", 1))

    badge = f"`{status}` · `{model}`"
    if repaired:
        badge += f" · **+1 repair used (attempts={attempts})**"
    st.markdown(badge)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LLM Latency", f"{float(ans.get('llm_latency_ms', 0.0)):.0f} ms")
    c2.metric("SQL Time", f"{float(ans.get('sql_elapsed_ms', 0.0)):.1f} ms")
    c3.metric("Tokens (In/Out)", f"{ans.get('input_tokens', 0)}/{ans.get('output_tokens', 0)}")
    c4.metric("Est. USD / 1k", f"${float(ans.get('estimated_usd_per_1k', 0.0)):.3f}")

    sql = str(ans.get("sql") or "")
    if sql:
        st.code(sql, language="sql")
    if ans.get("error"):
        st.error(str(ans["error"]))

    cols = ans.get("columns") or []
    rows = ans.get("rows") or []
    if cols and rows:
        st.dataframe(pd.DataFrame(rows, columns=cols), use_container_width=True, hide_index=True)
        if ans.get("truncated"):
            st.caption("Preview truncated to configured row limit.")
    elif status == "ok":
        st.info("Query executed cleanly and returned 0 rows.")
    elif status == "ddl_only":
        st.info("Custom DDL mode: SQL generated (no live SQLite rows attached).")


with st.sidebar:
    st.header("Configuration")
    api_url = st.text_input("FastAPI Gateway URL", value=API_BASE_URL).rstrip("/")
    health = _fetch_json(f"{api_url}/health")
    if health:
        st.success(
            f"API online (`v{health['version']}`) · DBs: `{health['databases_loaded']}`\n\n"
            f"Teacher: `{'ready' if health['teacher_configured'] else 'off'}` · "
            f"Specialist: `{'ready' if health['specialist_configured'] else 'off'}`"
        )
    else:
        st.warning("FastAPI gateway unreachable. Start with `docker compose up` or `uvicorn`.")

    mode = st.radio("Schema Source", ["Bundled SQLite DB", "Paste Custom DDL"])
    allow_repair = st.checkbox(
        "Allow +1 execution-error repair pass",
        value=False,
        help="Single-pass results remain default; repair runs are explicitly labeled.",
    )
    max_rows = st.slider("Preview Row Limit", min_value=10, max_value=500, value=100, step=10)

selected_db: str | None = None
custom_ddl: str | None = None

if mode == "Bundled SQLite DB":
    dbs = _fetch_json(f"{api_url}/v1/databases") or []
    if dbs:
        db_ids = [d["db_id"] for d in dbs]
        selected_db = st.selectbox("Select Database", db_ids)
        with st.expander("Inspect Schema Prefix (DDL + Sample Rows)", expanded=False):
            schema_resp = _fetch_json(f"{api_url}/v1/databases/{selected_db}/schema")
            if schema_resp:
                st.code(schema_resp["schema_text"], language="sql")
    else:
        st.info("No local SQLite DBs found on the API server. Switch to 'Paste Custom DDL'.")
else:
    custom_ddl = st.text_area(
        "Paste CREATE TABLE DDL (read-only validated)",
        height=180,
        placeholder=(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, tier TEXT);\n"
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, amount REAL);"
        ),
    )

question = st.text_area(
    "Question",
    height=90,
    placeholder="Which pro-tier user spent the most across all orders?",
)
evidence = st.text_input(
    "Optional Evidence / Domain Hint",
    placeholder="e.g., total spend refers to SUM(orders.amount)",
)

if st.button("Run Side-by-Side Comparison", type="primary", disabled=not question.strip()):
    payload = {
        "question": question.strip(),
        "db_id": selected_db if mode == "Bundled SQLite DB" else None,
        "custom_ddl": custom_ddl if mode == "Paste Custom DDL" else None,
        "evidence": evidence.strip(),
        "allow_repair": allow_repair,
        "max_rows": max_rows,
    }
    with st.spinner("Querying Teacher API and sqlsmith specialist in parallel..."):
        try:
            resp = httpx.post(f"{api_url}/v1/compare", json=payload, timeout=120.0)
            if resp.status_code >= 400:
                st.error(f"API Error ({resp.status_code}): {resp.text}")
            else:
                data = resp.json()
                match_flag = data.get("exact_result_match")
                if match_flag is True:
                    st.success("Result sets match identically (`bird_set`).")
                elif match_flag is False:
                    st.warning("Result sets differ between Teacher and Specialist.")

                left, right = st.columns(2)
                with left:
                    _render_answer("Teacher API", data["teacher"])
                with right:
                    _render_answer("sqlsmith Specialist (vLLM)", data["specialist"])
        except Exception as exc:
            st.error(f"Request failed: {exc}")
