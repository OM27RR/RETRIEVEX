"""ChatGPT-style Streamlit UI for MWI Enterprise Agentic Multi-Source RAG."""

from __future__ import annotations

import html
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.pipeline import build_session_guarded_pipeline, build_shared_resources


st.set_page_config(
    page_title="MWI Investigator • Agentic RAG",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


CHATGPT_CSS = """
<style>
/* Global dark ChatGPT palette */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #212121;
    color: #ececec;
}
[data-testid="stSidebar"] {
    background-color: #171717;
    border-right: 1px solid #262626;
}
[data-testid="stHeader"] {
    background: rgba(33, 33, 33, 0.85);
    backdrop-filter: blur(8px);
}
/* Hide Streamlit Deploy button & footer clutter while keeping sidebar toggle */
[data-testid="stToolbarActions"], #MainMenu, footer {
    visibility: hidden;
}

/* Centered reading column like ChatGPT */
[data-testid="stMainBlockContainer"] {
    max-width: 820px;
    padding-top: 1.5rem;
    padding-bottom: 6rem;
    margin: 0 auto;
}

/* Sidebar buttons styled as clean flat nav rows */
[data-testid="stSidebar"] .stButton > button {
    background-color: transparent;
    color: #ececec;
    border: 1px solid transparent !important;
    border-radius: 10px;
    text-align: left;
    justify-content: flex-start;
    padding: 0.45rem 0.65rem;
    font-size: 0.88rem;
    font-weight: 400;
    transition: background-color 0.15s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #262626;
    border-color: #303030 !important;
}

/* Top header bar inside main pane */
.chatgpt-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.25rem 0 1.25rem 0;
    margin-bottom: 0.5rem;
}
.model-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.38rem 0.85rem;
    border-radius: 12px;
    font-size: 0.98rem;
    font-weight: 600;
    color: #ececec;
    background: transparent;
    border: 1px solid #303030;
}
.status-pill {
    font-size: 0.78rem;
    color: #9ca3af;
    background: #2a2a2a;
    padding: 0.3rem 0.7rem;
    border-radius: 999px;
    border: 1px solid #383838;
}

/* Empty state hero like ChatGPT */
.hero-wrap {
    text-align: center;
    margin-top: 10vh;
    margin-bottom: 2rem;
}
.hero-title {
    font-size: 2rem;
    font-weight: 600;
    color: #f3f4f6;
    letter-spacing: -0.02em;
    margin-bottom: 0.5rem;
}
.hero-sub {
    font-size: 0.95rem;
    color: #9ca3af;
}

/* User bubble aligned right like ChatGPT */
.user-row {
    display: flex;
    justify-content: flex-end;
    margin: 1.1rem 0;
}
.user-bubble {
    background-color: #2f2f2f;
    color: #f3f4f6;
    padding: 0.75rem 1.1rem;
    border-radius: 20px;
    max-width: 78%;
    font-size: 0.96rem;
    line-height: 1.55;
    border: 1px solid #3a3a3a;
    word-wrap: break-word;
}

/* Assistant message clean column */
.assistant-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.82rem;
    color: #a1a1aa;
    margin-top: 0.6rem;
    margin-bottom: 0.25rem;
}
.assistant-avatar {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: #2f2f2f;
    border: 1px solid #444;
    color: #ececec;
    font-size: 0.75rem;
}

/* Bottom floating chat input pill */
[data-testid="stChatInput"] {
    max-width: 820px;
    margin: 0 auto;
}
[data-testid="stChatInput"] > div {
    background-color: #2f2f2f !important;
    border: 1px solid #424242 !important;
    border-radius: 26px !important;
    padding: 0.25rem 0.5rem !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
}
[data-testid="stChatInput"] textarea {
    color: #ececec !important;
}

/* Expanders compact dark styling */
[data-testid="stExpander"] {
    background-color: #1b1b1b;
    border: 1px solid #2e2e2e;
    border-radius: 12px;
    margin-top: 0.35rem;
}

/* Starter prompt cards */
.stButton > button[kind="secondary"] {
    background-color: #2a2a2a;
    border: 1px solid #3a3a3a;
    border-radius: 14px;
    color: #e5e7eb;
    padding: 0.65rem 0.85rem;
    font-size: 0.86rem;
    text-align: left;
}
.stButton > button[kind="secondary"]:hover {
    background-color: #343434;
    border-color: #525252;
}

/* Sidebar footer profile */
.sidebar-section-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #737373;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0.9rem 0 0.35rem 0.45rem;
}
.sidebar-profile {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.65rem 0.7rem;
    margin-top: 1.2rem;
    border-radius: 12px;
    background: #202020;
    border: 1px solid #2c2c2c;
}
.profile-avatar {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: #3b82f6;
    color: white;
    font-weight: 600;
    font-size: 0.8rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-right: 0.55rem;
}
</style>
"""


@st.cache_resource
def load_shared_resources():
    settings = get_settings()
    return build_shared_resources(settings), settings


def get_session_agent(api_key: str, shared: Dict[str, Any], settings: Any):
    cached_key = st.session_state.get("_agent_api_key", "")
    cached_agent = st.session_state.get("_session_agent")
    if cached_agent is not None and cached_key == api_key:
        return cached_agent
    agent = build_session_guarded_pipeline(api_key=api_key, shared=shared, settings=settings)
    st.session_state["_session_agent"] = agent
    st.session_state["_agent_api_key"] = api_key
    return agent


def _init_session_state() -> None:
    if "conversations" not in st.session_state:
        first_id = str(uuid.uuid4())[:8]
        st.session_state["conversations"] = {
            first_id: {"title": "New investigation", "messages": []}
        }
        st.session_state["active_chat_id"] = first_id
    if "active_view" not in st.session_state:
        st.session_state["active_view"] = "chat"


def _create_new_chat() -> None:
    convos = st.session_state["conversations"]
    for cid, cdata in convos.items():
        if not cdata["messages"] and cdata["title"] == "New investigation":
            st.session_state["active_chat_id"] = cid
            st.session_state["active_view"] = "chat"
            return
    new_id = str(uuid.uuid4())[:8]
    convos[new_id] = {
        "title": "New investigation",
        "messages": [],
    }
    st.session_state["active_chat_id"] = new_id
    st.session_state["active_view"] = "chat"


def _delete_chat(cid: str) -> None:
    convos = st.session_state["conversations"]
    convos.pop(cid, None)
    if not convos:
        new_id = str(uuid.uuid4())[:8]
        convos[new_id] = {"title": "New investigation", "messages": []}
        st.session_state["active_chat_id"] = new_id
    elif st.session_state["active_chat_id"] == cid:
        st.session_state["active_chat_id"] = list(convos.keys())[-1]


def _clear_all_chats() -> None:
    new_id = str(uuid.uuid4())[:8]
    st.session_state["conversations"] = {
        new_id: {"title": "New investigation", "messages": []}
    }
    st.session_state["active_chat_id"] = new_id
    st.session_state["active_view"] = "chat"


def render_guardrail_badges(report: Dict[str, Any]) -> None:
    checks = report.get("input", []) + report.get("output", [])
    if not checks:
        return
    cols = st.columns(min(len(checks), 4))
    for idx, chk in enumerate(checks):
        col = cols[idx % len(cols)]
        icon = "✅" if chk.get("passed") else "⚠️"
        col.markdown(f"**{icon} {chk.get('name', 'check')}**")
        col.caption(chk.get("reason", ""))


def render_eval_view(project_root: Path) -> None:
    st.markdown("### 📊 RAGAS Ablation & Embedding Benchmarks")
    report_path = project_root / "eval" / "sample_benchmark_report.json"
    if not report_path.exists():
        st.info("No benchmark report found yet. Run `python eval/run_eval.py` to generate one.")
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    meta = report.get("eval_metadata", {})
    if meta:
        st.caption(
            f"Eval Set: n={meta.get('dataset_size', 16)} "
            f"({meta.get('unstructured_only_count', 7)} unstructured, "
            f"{meta.get('structured_and_multihop_count', 9)} structured/multi-hop) • "
            f"Generator: {meta.get('generator_model', 'gpt-4o-mini')} • "
            f"Judge: {meta.get('judge_model', 'gpt-4o-mini')}"
        )

    subset = st.radio(
        "Evaluation Subset",
        options=["overall", "unstructured_only", "structured_and_multihop"],
        horizontal=True,
    )

    pipelines = report.get("pipelines", {})
    rows: List[Dict[str, Any]] = []
    table_data: Dict[str, Any] = {}
    for name, payload in pipelines.items():
        metrics = payload.get(subset, payload) if isinstance(payload, dict) and subset in payload else payload
        table_data[name] = metrics
        for metric_name, val in metrics.items():
            if metric_name in {
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
                "answer_correctness",
            }:
                rows.append({"Pipeline": name, "Metric": metric_name, "Score": val})

    if rows:
        df_plot = pd.DataFrame(rows)
        fig = px.bar(
            df_plot,
            x="Metric",
            y="Score",
            color="Pipeline",
            barmode="group",
            range_y=[0, 1.05],
            template="plotly_dark",
            title=f"4-Stage RAGAS Ablation ({subset})",
        )
        fig.update_layout(paper_bgcolor="#212121", plot_bgcolor="#212121")
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Pipeline Summary Table**")
        st.dataframe(pd.DataFrame(table_data).T, width="stretch")

    emb_rows = report.get("embedding_comparison", [])
    if emb_rows:
        st.divider()
        st.markdown("**OpenAI vs. Open-Source Embedding Comparison**")
        emb_df = pd.DataFrame(emb_rows)
        st.dataframe(emb_df, width="stretch")

        fig_emb = px.bar(
            emb_df,
            x="label",
            y="separation_margin",
            color="provider",
            text="dimension",
            template="plotly_dark",
            title="Cosine Separation Margin (Relevant - Irrelevant)",
        )
        fig_emb.update_layout(paper_bgcolor="#212121", plot_bgcolor="#212121")
        st.plotly_chart(fig_emb, width="stretch")


def render_architecture_view() -> None:
    st.markdown("### 🛡️ Agentic RAG Architecture & Guardrails")
    st.markdown(
        """
- **Orchestrator:** LangGraph ReAct agent (`gpt-4o-mini`) with two-way SQL + unstructured cross-verification.
- **Unstructured Retrieval:**
  - Format-aware Splitters (`MarkdownHeaderTextSplitter`, `RecursiveCharacterTextSplitter`, Semantic Chunker, Parent-Child mapping)
  - Hybrid Dense (`text-embedding-3-small`) + Exact-ID BM25 (`rank_bm25`)
  - Single-call `QueryPlan` (Self-Query metadata filter + RAG-Fusion RRF + Conditional HyDE) + FlashRank Cross-Encoder Re-Ranking
  - Exact BM25 `keyword_search_records` fallback tool
- **Structured Tools:**
  - Read-only SQLite (`mwi_enterprise.db`) with schema enum & date-range injection (`UPPER()/LOWER()` enforcement)
  - DuckDB & line-indexed log search (`logs/*.log`, `.csv`, `.json`)
- **Guardrails:** Prompt-injection filter, Topic-scope filter, Read-only SQL validator, PII/secret masking, and programmatic Citation Verifier.
        """
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### ✦ MWI RAG")
        if st.button("📝  New chat", width="stretch", key="btn_new_chat"):
            _create_new_chat()
            st.rerun()

        if st.button("💬  Investigation Chat", width="stretch", key="nav_chat"):
            st.session_state["active_view"] = "chat"
            st.rerun()

        if st.button("📊  RAGAS Benchmarks", width="stretch", key="nav_eval"):
            st.session_state["active_view"] = "eval"
            st.rerun()

        if st.button("🛡️  Architecture & Guardrails", width="stretch", key="nav_arch"):
            st.session_state["active_view"] = "arch"
            st.rerun()

        header_col, clear_col = st.columns([3, 2], gap="small", vertical_alignment="center")
        with header_col:
            st.markdown('<div class="sidebar-section-label">Recents</div>', unsafe_allow_html=True)
        with clear_col:
            convos = st.session_state["conversations"]
            if len(convos) > 1 or any(c["messages"] for c in convos.values()):
                if st.button("Clear all", key="btn_clear_all", width="stretch"):
                    _clear_all_chats()
                    st.rerun()

        for cid in reversed(list(convos.keys())):
            title = convos[cid]["title"]
            prefix = "▸ " if cid == st.session_state["active_chat_id"] and st.session_state["active_view"] == "chat" else ""
            chat_col, del_col = st.columns([5, 1], gap="small", vertical_alignment="center")
            with chat_col:
                if st.button(f"{prefix}{title}", key=f"recent_{cid}", width="stretch"):
                    st.session_state["active_chat_id"] = cid
                    st.session_state["active_view"] = "chat"
                    st.rerun()
            with del_col:
                if st.button("🗑️", key=f"del_{cid}", help="Delete chat", width="stretch"):
                    _delete_chat(cid)
                    st.rerun()

        has_key = bool(st.session_state.get("manual_openai_key", "").strip())
        key_status = "OpenAI Key Connected (Session)" if has_key else "Waiting for OpenAI Key"
        st.markdown(
            f"""
            <div class="sidebar-profile">
                <div style="display:flex;align-items:center;">
                    <span class="profile-avatar">MWI</span>
                    <div>
                        <div style="font-size:0.84rem;font-weight:600;color:#ececec;">MWI Investigator</div>
                        <div style="font-size:0.72rem;color:#9ca3af;">{key_status}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if has_key:
            if st.button("🔑 Change / Disconnect Key", key="btn_reset_key", width="stretch"):
                st.session_state.pop("manual_openai_key", None)
                st.session_state.pop("_session_agent", None)
                st.session_state.pop("_agent_api_key", None)
                st.rerun()


def render_message(msg: Dict[str, Any]) -> None:
    if msg["role"] == "user":
        safe_text = html.escape(msg["content"]).replace("\n", "<br>")
        st.markdown(
            f'<div class="user-row"><div class="user-bubble">{safe_text}</div></div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        '<div class="assistant-badge"><span class="assistant-avatar">✦</span><span>MWI Agentic RAG</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(msg["content"])

    report = msg.get("guardrail_report")
    trace = msg.get("tool_trace")
    if report or trace:
        col1, col2 = st.columns(2)
        if report:
            all_ok = report.get("all_passed", False)
            label = "🛡️ Guardrails: All Passed" if all_ok else "⚠️ Guardrail Alert"
            with col1:
                with st.expander(label, expanded=bool(msg.get("blocked"))):
                    render_guardrail_badges(report)
        if trace:
            with col2:
                with st.expander(f"🔧 Sources & Tool Trace ({len(trace)})"):
                    st.json(trace)


def render_chat_view(agent: Any) -> None:
    convo = st.session_state["conversations"][st.session_state["active_chat_id"]]
    messages = convo["messages"]

    st.markdown(
        """
        <div class="chatgpt-topbar">
            <div class="model-pill">MWI Agentic RAG <span style="color:#9ca3af;font-weight:400;">4.0</span></div>
            <div class="status-pill">SQLite • DuckDB • Hybrid + HyDE + Rerank</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not messages:
        st.markdown(
            """
            <div class="hero-wrap">
                <div class="hero-title">Ready to investigate MWI records?</div>
                <div class="hero-sub">Cross-verify SQLite ledgers, raw logs, corporate emails, Slack threads, and policies with verified citations.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        starters = [
            "Which creator received a major Q3 payout despite failing mandatory onboarding requirements? How much was paid, and who approved it?",
            "What is the title, severity, and owner of INC-2026-008, including the owner's full name and department?",
            "In logs/cloud_acl_audit.json, how many total events have status DENIED?",
            "Which creator received DMCA strike STR-001, and what was the reason for fraud override OVR-101?",
        ]
        c1, c2 = st.columns(2)
        for idx, prompt_text in enumerate(starters):
            target_col = c1 if idx % 2 == 0 else c2
            short_label = prompt_text if len(prompt_text) <= 78 else prompt_text[:75] + "..."
            if target_col.button(short_label, key=f"starter_{idx}", type="secondary", width="stretch"):
                st.session_state["prefill_query"] = prompt_text
                st.rerun()

    for msg in messages:
        render_message(msg)

    prefill = st.session_state.pop("prefill_query", None)
    typed = st.chat_input("Ask MWI Investigator anything across DB, logs, emails, Slack, or PDFs...")
    active_query = prefill or typed

    if active_query:
        if convo["title"] == "New investigation":
            convo["title"] = active_query[:34] + ("..." if len(active_query) > 34 else "")

        user_msg = {"role": "user", "content": active_query}
        messages.append(user_msg)
        render_message(user_msg)

        with st.spinner("Investigating across MWI data sources..."):
            out = agent.run(active_query)

        assistant_msg = {
            "role": "assistant",
            "content": out["answer"],
            "blocked": out.get("blocked", False),
            "guardrail_report": out["guardrail_report"],
            "tool_trace": out["tool_trace"],
        }
        messages.append(assistant_msg)
        st.rerun()


def main() -> None:
    st.markdown(CHATGPT_CSS, unsafe_allow_html=True)
    _init_session_state()

    with st.spinner("Initializing RETRIEVEX (loading MWI dataset & vector index)..."):
        shared, settings = load_shared_resources()

    render_sidebar()

    view = st.session_state["active_view"]
    if view == "eval":
        render_eval_view(settings.project_root)
        return
    if view == "arch":
        render_architecture_view()
        return

    manual_key = st.session_state.get("manual_openai_key", "").strip()
    if not manual_key:
        st.markdown(
            """
            <div class="hero-wrap">
                <div class="hero-title">RETRIEVEX • Enter Your OpenAI API Key</div>
                <div class="hero-sub">Enter your session OpenAI API key below to start investigating MWI records. Your key stays in your active browser session only.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("openai_key_form", clear_on_submit=True):
            key_input = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
            submitted = st.form_submit_button("Connect OpenAI Key", type="primary")
        if submitted:
            cleaned = key_input.strip()
            if cleaned.startswith("sk-"):
                st.session_state["manual_openai_key"] = cleaned
                st.rerun()
            else:
                st.error("Please enter a valid OpenAI API key starting with `sk-`.")
        return

    with st.spinner("Connecting session LLM & agent orchestrator..."):
        agent = get_session_agent(manual_key, shared, settings)

    render_chat_view(agent)


if __name__ == "__main__":
    main()
