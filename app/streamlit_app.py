"""ForgeAI web UI (stretch goal): build an agent from a brief + uploaded documents,
read its report, and chat with any produced agent.

Run locally:   streamlit run app/streamlit_app.py
Hosting:       see README "Hosting" (Hugging Face Spaces / Streamlit Community Cloud).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forgeai.chat import format_answer  # noqa: E402
from forgeai.config import Config  # noqa: E402
from forgeai.docs import SUPPORTED  # noqa: E402
from forgeai.factory import Factory  # noqa: E402
from forgeai.llm import LLM, selftest  # noqa: E402
from forgeai.runner import AgentRuntime, load_definition  # noqa: E402

RUNS = ROOT / "runs"
st.set_page_config(page_title="ForgeAI", page_icon="🛠️", layout="wide")


def sidebar_config() -> Config:
    base = Config.load(str(ROOT / "forge.json") if (ROOT / "forge.json").exists() else None)
    with st.sidebar:
        st.header("Model settings")
        backend = st.selectbox("Backend", ["ollama", "openai"], index=0 if base.backend == "ollama" else 1,
                               help="'openai' = any OpenAI-compatible server (LM Studio, vLLM, Groq …)")
        base_url = st.text_input("Base URL", base.base_url)
        api_key = st.text_input("API key (if the server needs one)", base.api_key, type="password")
        model = st.text_input("Worker model", base.model)
        judge = st.text_input("Judge model (different family)", base.judge_model)
        embed = st.text_input("Embedding model (blank = BM25 only)", base.embed_model)
        budget = st.number_input("Token budget per run", 50_000, 10_000_000, base.budget_tokens, step=50_000)
        cfg = Config(backend=backend, base_url=base_url, api_key=api_key, model=model, judge_model=judge,
                     embed_model=embed, budget_tokens=int(budget), budget_minutes=base.budget_minutes,
                     cache_dir=str(ROOT / ".forge_cache"))
        if st.button("Test connection"):
            with st.spinner("Calling the models…"):
                st.json(selftest(cfg))
    return cfg


def list_runs() -> list[Path]:
    if not RUNS.exists():
        return []
    return sorted((p for p in RUNS.iterdir() if (p / "agent_definition.json").exists()),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def build_tab(cfg: Config) -> None:
    st.subheader("Build an agent")
    st.caption("Write a one-paragraph brief and upload the documents. The factory runs unattended: it records "
               "its own assumptions for the clarifying questions, generates evals, and improves the agent.")
    brief = st.text_area("Brief", height=120,
                         placeholder="I need an assistant that answers HR policy questions for shore staff …")
    files = st.file_uploader("Documents", accept_multiple_files=True,
                             type=[e.lstrip(".") for e in sorted(SUPPORTED)])
    c1, c2, c3 = st.columns(3)
    name = c1.text_input("Run name", f"run-{dt.datetime.now():%Y%m%d-%H%M}")
    notes = c2.text_area("Requester notes (optional)", height=68,
                         help="If given, clarifying questions are answered from these notes.")
    tournament = c3.checkbox("Prompt tournament", help="Compare 3 system-prompt styles before optimizing")
    if st.button("Build agent", type="primary", disabled=not (brief.strip() and files)):
        out = RUNS / name
        if out.exists():
            st.error(f"A run named '{name}' already exists. Choose another name.")
            return
        docs_dir = Path(tempfile.mkdtemp()) / "docs"
        docs_dir.mkdir()
        for f in files:
            (docs_dir / Path(f.name).name).write_bytes(f.getbuffer())
        log_box = st.empty()
        lines: list[str] = []

        def progress(msg: str) -> None:
            lines.append(msg)
            log_box.code("\n".join(lines[-40:]), language="text")

        try:
            with st.spinner("Factory running — this takes a while on a local model…"):
                res = Factory(cfg, out, progress=progress).build(
                    brief, docs_dir, mode="notes" if notes.strip() else "unattended", notes=notes,
                    run_tournament=tournament)
        except Exception as e:  # noqa: BLE001 — show the error in the UI, keep the app alive
            st.error(f"Build failed: {type(e).__name__}: {e}")
            return
        s = res["scores"]
        st.success(f"Done: {s['passed']}/{s['total']} eval cases pass ({s['pass_rate']:.0%}). "
                   f"Stop reason: {res['stop_reason']}")
        st.markdown((out / "report.md").read_text(encoding="utf-8"))


def report_tab() -> None:
    runs = list_runs()
    if not runs:
        st.info("No runs yet. Build an agent first, or run scripts/run_demos.")
        return
    run = st.selectbox("Run", runs, format_func=lambda p: p.name, key="report_run")
    t1, t2, t3, t4 = st.tabs(["Report", "Requirements", "Eval set", "Agent definition"])
    t1.markdown((run / "report.md").read_text(encoding="utf-8"))
    t2.markdown((run / "01_requirements" / "requirements.md").read_text(encoding="utf-8"))
    ev = json.loads((run / "03_evals" / "evalset.json").read_text(encoding="utf-8"))
    t3.dataframe([{k: c.get(k) for k in ("id", "type", "split", "question", "expected_behavior")}
                  for c in ev["cases"]], use_container_width=True)
    t4.json(json.loads((run / "agent_definition.json").read_text(encoding="utf-8")))


def chat_tab(cfg: Config) -> None:
    runs = list_runs()
    if not runs:
        st.info("No agents yet.")
        return
    run = st.selectbox("Agent", runs, format_func=lambda p: p.name, key="chat_run")
    key = f"rt::{run}::{cfg.model}"
    if st.session_state.get("rt_key") != key:
        with st.spinner("Loading agent and indexing its documents…"):
            st.session_state.rt = AgentRuntime(load_definition(run / "agent_definition.json"), LLM(cfg))
        st.session_state.rt_key = key
        st.session_state.history = []
    rt: AgentRuntime = st.session_state.rt
    st.caption(f"{rt.d['name']} · tools: {', '.join(rt.tool_names) or 'none'} · {len(rt.chunks)} chunks · "
               f"retrieval {rt.retriever.effective_mode}")
    for h in st.session_state.history:
        with st.chat_message(h["role"]):
            st.markdown(h["display"])
    q = st.chat_input("Ask the agent")
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                hist = [{"role": h["role"], "content": h["content"]} for h in st.session_state.history]
                res = rt.ask(q, hist)
            shown = format_answer(res)
            st.markdown(shown.replace("\n", "  \n"))
            with st.expander("Retrieved sources and tool calls"):
                st.json({"retrieved": res["retrieved"], "tool_calls": res["tool_calls"]})
        st.session_state.history += [{"role": "user", "content": q, "display": q},
                                     {"role": "assistant", "content": res.get("answer", ""), "display": shown}]


def main() -> None:
    st.title("ForgeAI")
    st.caption("Brief + documents in → tested agent and an honest quality report out.")
    cfg = sidebar_config()
    b, r, c = st.tabs(["Build", "Reports", "Chat"])
    with b:
        build_tab(cfg)
    with r:
        report_tab()
    with c:
        chat_tab(cfg)


main()
