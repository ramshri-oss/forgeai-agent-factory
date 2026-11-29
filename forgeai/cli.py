"""ForgeAI CLI entrypoint (`run`, `chat`, `eval`, `inspect`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forgeai.config import ForgeConfig
from forgeai.ingestion.loader import inspect_documents
from forgeai.llm import OpenAICompatibleClient
from forgeai.pipeline.baseline import compare_factory_vs_baseline
from forgeai.pipeline.judge import evaluate_case
from forgeai.pipeline.optimizer import compute_iteration_metrics
from forgeai.pipeline.orchestrator import run_factory
from forgeai.pipeline.regression import run_regression_check
from forgeai.runtime.runner import AgentRunner, load_agent_definition
from forgeai.schemas import EvalCase, RequirementsDoc

app = typer.Typer(
    name="forgeai",
    help="ForgeAI — The Agent That Builds Agents.",
    add_completion=False,
)
console = Console()


def _resolve_brief(brief: Optional[str], brief_file: Optional[Path]) -> str:
    if brief_file is not None:
        if not brief_file.exists():
            raise typer.BadParameter(f"Brief file not found: {brief_file}")
        text = brief_file.read_text(encoding="utf-8").strip()
        if text:
            return text
    if brief and brief.strip():
        return brief.strip()
    raise typer.BadParameter("Provide either --brief or --brief-file.")


@app.command()
def inspect(
    docs: Path = typer.Option(..., "--docs", "-d", help="Path to documents folder"),
) -> None:
    """Inspect documents in a folder (PDF, CSV, TXT, MD) without calling an LLM."""
    inv = inspect_documents(docs)
    table = Table(title=f"Document Inventory ({inv.total_files} files)")
    table.add_column("Filename", style="cyan")
    table.add_column("Type")
    table.add_column("Pages/Rows", justify="right")
    table.add_column("Top Topics / Columns")
    for doc in inv.documents:
        extra = f"Cols: {', '.join(doc.columns)}" if doc.columns else ", ".join(doc.extracted_topics[:6])
        table.add_row(doc.filename, doc.file_type, str(doc.num_pages_or_rows), extra)
    console.print(table)


@app.command()
def run(
    docs: Path = typer.Option(..., "--docs", "-d", help="Path to source document folder"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory for generated artifacts"),
    brief: Optional[str] = typer.Option(None, "--brief", "-b", help="One-paragraph brief text"),
    brief_file: Optional[Path] = typer.Option(None, "--brief-file", "-f", help="Path to text file containing brief"),
    non_interactive: bool = typer.Option(
        False, "--non-interactive", "--auto", help="Run unattended without terminal prompts"
    ),
    strict_groundability: bool = typer.Option(
        False, "--strict-groundability", help="Halt even on PARTIAL groundability gaps"
    ),
    no_tournament: bool = typer.Option(
        False, "--no-tournament", help="Disable Prompt Tournament and use primary candidate"
    ),
    tournament_full: bool = typer.Option(
        False, "--tournament-full", help="Run Prompt Tournament on all eval cases instead of stratified slice"
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Override FORGEAI_MODEL"),
    judge_model: Optional[str] = typer.Option(None, "--judge-model", help="Override FORGEAI_JUDGE_MODEL"),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Token budget per run"),
    max_latency: Optional[float] = typer.Option(None, "--max-latency", help="Latency budget in seconds"),
    max_iterations: int = typer.Option(3, "--max-iterations", min=0, max=3, help="Max critic-optimizer loops (<=3)"),
    checkpoint: bool = typer.Option(False, "--checkpoint", help="Pause after intake so requester can approve/edit requirements.json"),
    resume: bool = typer.Option(False, "--resume", help="Resume from saved intermediate artifacts in output dir"),
) -> None:
    """Run the full ForgeAI factory on a brief and document folder."""
    brief_text = _resolve_brief(brief, brief_file)
    config = ForgeConfig.from_env(
        model=model,
        judge_model=judge_model,
        max_tokens_budget=max_tokens,
        max_latency_sec=max_latency,
        max_iterations=max_iterations,
    )
    llm = OpenAICompatibleClient(config)

    def _cli_answer(question: str, idx: int, total: int) -> str:
        console.print(f"\n[bold cyan][Clarifying {idx}/{total}][/bold cyan] {question}")
        return typer.prompt("Your answer", default="", show_default=False)

    def _cli_checkpoint(req: RequirementsDoc, req_path: Path) -> Optional[RequirementsDoc]:
        console.print(
            Panel(
                f"Scope: {req.scope}\n"
                f"Audience: {req.audience}\n"
                f"Tone: {req.tone}\n"
                f"Must answer: {req.must_answer_topics}\n"
                f"Must refuse: {req.must_refuse_topics}\n\n"
                f"Saved to: {req_path}",
                title="Human Checkpoint — Review Requirements",
            )
        )
        console.print("Edit the JSON file on disk if needed, then press Enter to proceed (or type 'abort').")
        choice = typer.prompt("Approve requirements? [enter=proceed / abort]", default="proceed")
        if choice.strip().lower() in {"abort", "no", "n", "cancel"}:
            return None
        return RequirementsDoc.model_validate_json(req_path.read_text(encoding="utf-8"))

    console.print(Panel.fit(f"ForgeAI Factory | Model: [bold]{config.model}[/bold] | Docs: {docs}"))

    result = run_factory(
        brief=brief_text,
        docs_dir=docs,
        output_dir=out,
        llm=llm,
        config=config,
        non_interactive=non_interactive,
        strict_groundability=strict_groundability,
        enable_tournament=not no_tournament,
        tournament_full=tournament_full,
        answer_fn=None if non_interactive else _cli_answer,
        checkpoint_fn=_cli_checkpoint if (checkpoint and not non_interactive) else None,
        resume=resume,
        on_stage=lambda msg: console.print(f"[bold green]>[/bold green] {msg}"),
    )

    if result.halted:
        console.print(
            Panel(
                f"[bold red]HALTED AT GROUNDABILITY GUARD ({result.groundability.verdict.value})[/bold red]\n\n"
                f"{result.groundability.summary}\n\n"
                f"See: {out / 'groundability_report.md'}",
                title="Ungroundable Brief",
            )
        )
        raise typer.Exit(code=2)

    assert result.scorecard is not None and result.agent_definition is not None
    console.print(
        Panel(
            f"[bold green]Factory Complete[/bold green]\n"
            f"Agent: [bold]{result.agent_definition.name}[/bold]\n"
            f"Tools attached: {result.agent_definition.tools}\n"
            f"Final pass rate: [bold]{result.scorecard.final_pass_rate:.1%}[/bold]\n"
            f"Artifacts written to: {out}\n"
            f"Run chat with: [cyan]forgeai chat --agent {out}[/cyan]",
            title="ForgeAI Summary",
        )
    )


@app.command()
def chat(
    agent: Path = typer.Option(..., "--agent", "-a", help="Path to output dir or agent_definition.json"),
    query: Optional[str] = typer.Option(None, "--query", "-q", help="Single-turn query (exits after response)"),
    docs: Optional[Path] = typer.Option(None, "--docs", "-d", help="Optional override for docs directory"),
    model: Optional[str] = typer.Option(None, "--model", help="Override FORGEAI_MODEL"),
    trace: bool = typer.Option(False, "--trace", help="Show retrieved chunks, scores, and tool outputs"),
) -> None:
    """Generic runnable chat runner loading any produced AgentDefinition."""
    agent_def = load_agent_definition(agent)
    config = ForgeConfig.from_env(model=model)
    llm = OpenAICompatibleClient(config)
    runner = AgentRunner(
        agent_def,
        llm,
        docs_dir_override=docs,
        embedding_backend=config.embedding_backend,
        embedding_model=config.embedding_model,
    )

    def _print_trace(res) -> None:
        if res.retrieved_chunks:
            console.print("[dim]-- Retrieved Evidence --[/dim]")
            for ch in res.retrieved_chunks:
                console.print(f"[dim]  [{ch.score:.3f}] {ch.source_document} ({ch.page_or_row})[/dim]")
        if res.tool_calls:
            console.print("[dim]-- Tool Calls --[/dim]")
            for tc in res.tool_calls:
                console.print(f"[dim]  {tc.tool_name}({tc.arguments}) -> {tc.output[:160]}[/dim]")

    if query:
        res = runner.ask(query, case_id="cli_query")
        console.print(res.answer)
        if trace:
            _print_trace(res)
        elif res.tool_calls:
            console.print(f"\n[dim]Tools used: {[tc.tool_name for tc in res.tool_calls]}[/dim]")
        return

    console.print(
        Panel(
            f"Agent: [bold]{agent_def.name}[/bold] (v{agent_def.version})\n"
            f"Tools: {agent_def.tools or ['none']}\n"
            f"Commands: '/trace' to toggle evidence ledger, 'exit' to quit.",
            title="ForgeAI Chat Runner",
        )
    )
    history: List[dict] = []
    show_trace = trace
    while True:
        try:
            user_input = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() == "/trace":
            show_trace = not show_trace
            console.print(f"[dim]Evidence trace {'ON' if show_trace else 'OFF'}[/dim]")
            continue
        if user_input.lower() in {"exit", "quit", ":q"}:
            break
        res = runner.ask(user_input, history=history)
        console.print(f"\n[bold green]{agent_def.name}:[/bold green] {res.answer}")
        if show_trace:
            _print_trace(res)
        elif res.tool_calls:
            console.print(f"[dim]Tools called: {[tc.tool_name for tc in res.tool_calls]}[/dim]")
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": res.answer})


@app.command(name="eval")
def evaluate_cmd(
    agent: Path = typer.Option(..., "--agent", "-a", help="Path to output dir or agent_definition.json"),
    evals: Path = typer.Option(..., "--evals", "-e", help="Path to eval_set.json"),
    docs: Optional[Path] = typer.Option(None, "--docs", "-d", help="Optional override for docs directory"),
    model: Optional[str] = typer.Option(None, "--model", help="Override FORGEAI_MODEL"),
    judge_model: Optional[str] = typer.Option(None, "--judge-model", help="Override FORGEAI_JUDGE_MODEL"),
) -> None:
    """Evaluate a produced agent definition against an eval_set.json."""
    agent_def = load_agent_definition(agent)
    raw_cases = json.loads(evals.read_text(encoding="utf-8"))
    eval_cases = [EvalCase.model_validate(c) for c in raw_cases]

    config = ForgeConfig.from_env(model=model, judge_model=judge_model)
    llm = OpenAICompatibleClient(config)
    runner = AgentRunner(
        agent_def,
        llm,
        docs_dir_override=docs,
        embedding_backend=config.embedding_backend,
        embedding_model=config.embedding_model,
    )
    inv = inspect_documents(runner.docs_dir)
    valid_files = {d.filename for d in inv.documents}

    executions = []
    verdicts = []
    for case in eval_cases:
        ex = runner.ask(case.question, case_id=case.case_id, category=case.category)
        v = evaluate_case(case, ex, valid_files, agent_def.output_contract, llm, config)
        executions.append(ex)
        verdicts.append(v)

    metrics = compute_iteration_metrics(0, verdicts, executions, elapsed_sec=0.0)
    console.print(json.dumps(metrics.model_dump(), indent=2))


@app.command()
def regress(
    agent: Path = typer.Option(..., "--agent", "-a", help="Existing factory run directory containing agent_definition.json and eval_set.json"),
    docs: Path = typer.Option(..., "--docs", "-d", help="Updated document folder to test against old eval_set.json"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Directory for regression_report.md/json"),
    model: Optional[str] = typer.Option(None, "--model", help="Override FORGEAI_MODEL"),
    judge_model: Optional[str] = typer.Option(None, "--judge-model", help="Override FORGEAI_JUDGE_MODEL"),
) -> None:
    """Regression mode: re-run saved eval_set.json when docs change and report what broke."""
    config = ForgeConfig.from_env(model=model, judge_model=judge_model)
    llm = OpenAICompatibleClient(config)
    summary = run_regression_check(agent, docs, llm, config, output_dir=out or agent)
    console.print(summary["report_markdown"])


@app.command(name="compare-baseline")
def compare_baseline_cmd(
    factory: Path = typer.Option(..., "--factory", "-f", help="Factory output directory"),
    baseline: Path = typer.Option(..., "--baseline", "-b", help="Path to hand-written baseline agent JSON"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output directory for baseline_comparison.md"),
    model: Optional[str] = typer.Option(None, "--model", help="Override FORGEAI_MODEL"),
    judge_model: Optional[str] = typer.Option(None, "--judge-model", help="Override FORGEAI_JUDGE_MODEL"),
) -> None:
    """Compare the factory-built agent against a hand-written baseline on the same eval set."""
    config = ForgeConfig.from_env(model=model, judge_model=judge_model)
    llm = OpenAICompatibleClient(config)
    res = compare_factory_vs_baseline(factory, baseline, llm, config, output_dir=out or factory)
    console.print(res["report_markdown"])


if __name__ == "__main__":
    sys.exit(app())
