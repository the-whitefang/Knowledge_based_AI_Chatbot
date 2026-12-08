"""Small local Streamlit chat UI backed by the GraphRAG command-line interface."""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import time
from pathlib import Path

import streamlit as st

from query_audit import append_query_event, redact_sensitive

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "articles.json"
QUERY_HISTORY = ROOT / "logs" / "streamlit-query-history.jsonl"


def article_sources() -> list[dict]:
    if not MANIFEST.exists():
        return []
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def ask_graph(query: str, method: str) -> str:
    graphrag = ROOT / ".venv" / "bin" / "graphrag"
    command = [str(graphrag), "query", "--query", query, "--root", str(ROOT), "--method", method]
    env = os.environ.copy()
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(detail[-4000:] or "GraphRAG query failed.")
    return result.stdout.strip()


st.set_page_config(page_title="Mars Mission Knowledge Graph", page_icon="🚀")
st.title("Mars Mission Knowledge Graph")
st.caption("Answers are generated from the local GraphRAG index. Confirm claims against the cited Wikipedia sources.")

if not (ROOT / "output").exists():
    st.info("No GraphRAG index is present yet. Follow README.md to import articles and run indexing.")

method = st.sidebar.selectbox("Search method", ["local", "global"], index=0)
with st.sidebar.expander("Article sources", expanded=False):
    sources = article_sources()
    if sources:
        for item in sources:
            st.markdown(f"[{item['title']}]({item['source_url']})")
            st.caption(f"Retrieved {item['retrieved_at']} · {item['license']}")
    else:
        st.caption("Import articles first to list their source URLs and attribution.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "audit_session_id" not in st.session_state:
    st.session_state.audit_session_id = secrets.token_hex(8)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask about a Mars mission, rover, or relationship…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        started = time.monotonic()
        status = "success"
        error_type = None
        try:
            answer = ask_graph(prompt, method)
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            status = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "error"
            error_type = type(exc).__name__
            answer = redact_sensitive(f"GraphRAG could not answer: {exc}")
        duration_ms = round((time.monotonic() - started) * 1000)
        try:
            append_query_event(
                QUERY_HISTORY,
                {
                    "schema_version": 1,
                    "event": "graphrag_query_completed",
                    "session_id": st.session_state.audit_session_id,
                    "method": method,
                    "status": status,
                    "duration_ms": duration_ms,
                    "question": prompt,
                    "answer": answer,
                    "error_type": error_type,
                },
            )
        except OSError as log_error:
            st.warning(f"The answer was returned, but its audit log could not be saved: {type(log_error).__name__}")

        if status == "success":
            st.markdown(answer)
        else:
            st.error(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
