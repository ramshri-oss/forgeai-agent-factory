"""Streamlit web UI for ForgeAI factory, artifact inspector, and generic agent chat runner."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import List

import streamlit as st

from forgeai.config import ForgeConfig, load_env
from forgeai.ingestion.loader import inspect_documents
from forgeai.llm import OpenAICompatibleClient
from forgeai.pipeline.baseline import compare_factory_vs_baseline
from forgeai.pipeline.orchestrator import run_factory
from forgeai.pipeline.regression import run_regression_check
from forgeai.runtime.runner import AgentRunner, load_agent_definition

ROOT = Path(__file__).resolve().parent
DEMOS_DIR = ROOT / "demos"
RUNS_DIR = ROOT / "runs"

load_env(ROOT / ".env")
st.set_page_config(page_title="ForgeAI — Agent Factory", layout="wide")

for _secret_key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "FORGEAI_MODEL", "FORGEAI_JUDGE_MODEL"):
    if not os.getenv(_secret_key):
        try:
            if _secret_key in st.secrets:
                os.environ[_secret_key] = str(st.secrets[_secret_key]).strip()
        except Exception:
            pass

st.title("ForgeAI — The Agent That Builds Agents")
st.caption("Build, ground-check, tournament-test, optimize, and chat with grounded RAG + tool agents.")

with st.sidebar:
    st.header("Model & Budget Settings")
    defaults = ForgeConfig.from_env()
    base_url = st.text_input("OpenAI-Compatible Base URL", value=defaults.base_url)
    api_key = st.text_input("API Key", value=defaults.api_key, type="password")
    model_name = st.text_input("Factory / Agent Model", value=defaults.model)
    judge_model = st.text_input("Judge Model (blinded)", value=defaults.judge_model)
    max_tokens = st.number_input("Token Budget", min_value=10000, max_value=2000000, value=defaults.max_tokens_budget, step=10000)
    max_latency = st.number_input("Latency Budget (sec)", min_value=30.0, max_value=3600.0, value=float(defaults.max_latency_sec), step=30.0)
    enable_tournament = st.checkbox("Enable Prompt Tournament (3 candidates)", value=True)


def _make_config() -> ForgeConfig:
    clean_model = model_name.strip()
    clean_judge = (judge_model or model_name).strip()
    return ForgeConfig(
        api_key=api_key.strip(),
        base_url=base_url.strip(),
        model=clean_model,
        judge_model=clean_judge,
        max_tokens_budget=int(max_tokens),
        max_latency_sec=float(max_latency),
    )


def _list_run_dirs() -> List[Path]:
    if not RUNS_DIR.exists():
        return []
    return sorted([p for p in RUNS_DIR.iterdir() if p.is_dir() and (p / "agent_definition.json").exists()])


tab_factory, tab_inspect, tab_chat, tab_stretch = st.tabs(
    ["1. Run Factory", "2. Artifacts & Scorecard", "3. Chat Runner", "4. Regression & Baseline"]
)

with tab_factory:
    st.subheader("Create & Optimize an Agent")
    preset = st.selectbox(
        "Source Preset (or Custom)",
        ["Custom Upload", "drydock_safety", "makerspace_quoter", "ungroundable_test"],
    )

    default_brief = ""
    preset_docs_dir: Path | None = None
    if preset != "Custom Upload":
        p_dir = DEMOS_DIR / preset
        if (p_dir / "brief.txt").exists():
            default_brief = (p_dir / "brief.txt").read_text(encoding="utf-8").strip()
        preset_docs_dir = p_dir / "docs"

    brief_text = st.text_area("One-Paragraph Brief", value=default_brief, height=110)
    run_name = st.text_input("Output Folder Name (under runs/)", value=preset if preset != "Custom Upload" else "custom_agent")

    uploaded_files = None
    if preset == "Custom Upload":
        uploaded_files = st.file_uploader(
            "Upload Documents (.pdf, .csv, .txt, .md)",
            accept_multiple_files=True,
            type=["pdf", "csv", "txt", "md"],
        )
    elif preset_docs_dir and preset_docs_dir.exists():
        inv = inspect_documents(preset_docs_dir)
        st.info(f"Using {inv.total_files} files from `{preset_docs_dir}`: {[d.filename for d in inv.documents]}")

    strict_guard = st.checkbox("Strict Groundability Guard (halt even on PARTIAL gaps)", value=False)

    if st.button("Run Factory (Unattended)", type="primary"):
        if not brief_text.strip():
            st.error("Please enter a brief.")
        elif preset == "Custom Upload" and not uploaded_files:
            st.error("Please upload at least one document.")
        else:
            try:
                cfg = _make_config()
                llm = OpenAICompatibleClient(cfg)
                out_dir = RUNS_DIR / run_name.strip()

                with tempfile.TemporaryDirectory() as tmp_docs:
                    if preset == "Custom Upload" and uploaded_files:
                        docs_target = Path(tmp_docs)
                        for uf in uploaded_files:
                            (docs_target / uf.name).write_bytes(uf.getvalue())
                    else:
                        assert preset_docs_dir is not None
                        docs_target = preset_docs_dir

                    status_box = st.status("Running ForgeAI Factory...", expanded=True)
                    result = run_factory(
                        brief=brief_text,
                        docs_dir=docs_target,
                        output_dir=out_dir,
                        llm=llm,
                        config=cfg,
                        non_interactive=True,
                        strict_groundability=strict_guard,
                        enable_tournament=enable_tournament,
                        on_stage=lambda m: status_box.write(m),
                    )
                    if result.halted:
                        status_box.update(label="Halted at Groundability Guard", state="error")
                        st.error(result.groundability.summary)
                        st.markdown(result.report_markdown)
                    else:
                        status_box.update(label="Factory Complete!", state="complete")
                        assert result.scorecard is not None
                        st.success(f"Final pass rate: {result.scorecard.final_pass_rate:.1%} | Saved to {out_dir}")
                        st.markdown(result.report_markdown)
            except Exception as exc:
                st.exception(exc)

with tab_inspect:
    st.subheader("Produced Artifacts & Honest Scorecard")
    runs = _list_run_dirs()
    if not runs:
        st.info("No completed agent runs found in `runs/` yet. Run the factory in Tab 1 or via CLI.")
    else:
        chosen = st.selectbox("Select Run", runs, format_func=lambda p: p.name)
        report_file = chosen / "report.md"
        scorecard_file = chosen / "scorecard.json"
        agent_file = chosen / "agent_definition.json"

        col1, col2 = st.columns(2)
        with col1:
            if scorecard_file.exists():
                sc = json.loads(scorecard_file.read_text(encoding="utf-8"))
                st.metric("Final Pass Rate", f"{sc['final_pass_rate']:.1%}")
                st.json(sc["iterations"])
        with col2:
            if agent_file.exists():
                ag = json.loads(agent_file.read_text(encoding="utf-8"))
                st.write("**Attached Tools:**", ag.get("tools", []))
                st.write("**Retrieval Config:**", ag.get("retrieval_config", {}))
        if report_file.exists():
            st.markdown(report_file.read_text(encoding="utf-8"))

with tab_chat:
    st.subheader("Generic Agent Chat Runner")
    runs = _list_run_dirs()
    if not runs:
        st.info("Build an agent first so it appears under `runs/`.")
    else:
        chat_run = st.selectbox("Select Agent to Chat With", runs, format_func=lambda p: p.name, key="chat_run")
        show_trace = st.checkbox("Show Evidence & Tool Trace", value=True)
        agent_def = load_agent_definition(chat_run)
        st.caption(f"Loaded `{agent_def.name}` (v{agent_def.version}) | Tools: {agent_def.tools or ['none']}")

        if "chat_histories" not in st.session_state:
            st.session_state.chat_histories = {}
        history = st.session_state.chat_histories.setdefault(chat_run.name, [])

        for msg in history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        prompt_q = st.chat_input("Ask the generated agent a question...")
        if prompt_q:
            history.append({"role": "user", "content": prompt_q})
            with st.chat_message("user"):
                st.write(prompt_q)
            with st.chat_message("assistant"):
                try:
                    cfg = _make_config()
                    llm = OpenAICompatibleClient(cfg)
                    runner = AgentRunner(agent_def, llm)
                    res = runner.ask(prompt_q, history=history[:-1])
                    st.write(res.answer)
                    if show_trace:
                        with st.expander("Evidence & Tool Trace"):
                            st.write("**Retrieved Chunks:**")
                            for ch in res.retrieved_chunks:
                                st.write(f"- `{ch.source_document}` ({ch.page_or_row}, score={ch.score:.3f})")
                            if res.tool_calls:
                                st.write("**Tool Calls:**")
                                for tc in res.tool_calls:
                                    st.code(f"{tc.tool_name}({tc.arguments}) -> {tc.output}")
                    history.append({"role": "assistant", "content": res.answer})
                except Exception as exc:
                    body = getattr(exc, "body", None)
                    st.error(f"{type(exc).__name__}: {exc}" + (f"\n\nDetails: {body}" if body else ""))

with tab_stretch:
    st.subheader("Regression Mode & Factory vs Human Baseline")
    runs = _list_run_dirs()
    if not runs:
        st.info("Run the factory first to test regression or baseline comparison.")
    else:
        target_run = st.selectbox("Target Factory Run", runs, format_func=lambda p: p.name, key="stretch_run")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Regression Check")
            upd_docs = st.text_input("Updated Docs Directory", value=str(DEMOS_DIR / "drydock_safety" / "docs"))
            if st.button("Run Regression Check"):
                try:
                    cfg = _make_config()
                    llm = OpenAICompatibleClient(cfg)
                    reg = run_regression_check(target_run, Path(upd_docs), llm, cfg, output_dir=target_run)
                    st.markdown(reg["report_markdown"])
                except Exception as exc:
                    body = getattr(exc, "body", None)
                    st.error(f"{type(exc).__name__}: {exc}" + (f"\n\nDetails: {body}" if body else ""))
        with c2:
            st.markdown("### Factory vs Human Baseline")
            base_path = st.text_input("Human Baseline JSON", value=str(DEMOS_DIR / "drydock_safety" / "human_baseline_agent.json"))
            if st.button("Compare Against Human Baseline"):
                try:
                    cfg = _make_config()
                    llm = OpenAICompatibleClient(cfg)
                    cmp_res = compare_factory_vs_baseline(target_run, Path(base_path), llm, cfg, output_dir=target_run)
                    st.markdown(cmp_res["report_markdown"])
                except Exception as exc:
                    body = getattr(exc, "body", None)
                    st.error(f"{type(exc).__name__}: {exc}" + (f"\n\nDetails: {body}" if body else ""))
