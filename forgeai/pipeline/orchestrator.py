"""End-to-end ForgeAI factory orchestrator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClientProtocol
from forgeai.pipeline.eval_gen import generate_eval_set
from forgeai.pipeline.generator import generate_agent_and_candidates, run_prompt_tournament
from forgeai.pipeline.groundability import run_groundability_guard
from forgeai.pipeline.intake import run_intake
from forgeai.pipeline.optimizer import run_critic_optimizer_loop
from forgeai.pipeline.reporter import build_honest_report
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    GroundabilityReport,
    RequirementsDoc,
    Scorecard,
    TournamentResult,
)


@dataclass
class FactoryResult:
    output_dir: Path
    halted: bool
    requirements: RequirementsDoc
    groundability: GroundabilityReport
    agent_definition: Optional[AgentDefinition] = None
    eval_cases: Optional[List[EvalCase]] = None
    tournament: Optional[TournamentResult] = None
    scorecard: Optional[Scorecard] = None
    report_markdown: str = ""


def _write_json(path: Path, data) -> None:
    if hasattr(data, "model_dump"):
        payload = data.model_dump(mode="json")
    elif isinstance(data, list):
        payload = [x.model_dump(mode="json") if hasattr(x, "model_dump") else x for x in data]
    else:
        payload = data
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_factory(
    brief: str,
    docs_dir: Path,
    output_dir: Path,
    llm: LLMClientProtocol,
    config: ForgeConfig,
    *,
    non_interactive: bool = False,
    strict_groundability: bool = False,
    enable_tournament: bool = True,
    tournament_full: bool = False,
    answer_fn: Optional[Callable[[str, int, int], str]] = None,
    predefined_answers: Optional[List[str]] = None,
    checkpoint_fn: Optional[Callable[[RequirementsDoc, Path], Optional[RequirementsDoc]]] = None,
    resume: bool = False,
    on_stage: Optional[Callable[[str], None]] = None,
) -> FactoryResult:
    """Execute the full ForgeAI pipeline from brief + docs to tested, optimized agent."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    docs_path = Path(docs_dir)

    def notify(msg: str) -> None:
        if on_stage:
            on_stage(msg)

    req_path = out / "requirements.json"
    if resume and req_path.exists():
        notify("Resuming from existing requirements.json...")
        requirements = RequirementsDoc.model_validate_json(req_path.read_text(encoding="utf-8"))
    else:
        notify("Intake interviewer: inspecting documents and gathering requirements...")
        requirements = run_intake(
            brief,
            docs_path,
            llm,
            non_interactive=non_interactive,
            answer_fn=answer_fn,
            predefined_answers=predefined_answers,
        )
        _write_json(req_path, requirements)

    if checkpoint_fn is not None and not (resume and (out / "groundability_report.json").exists()):
        notify("Human checkpoint: waiting for approval/edits to requirements.json...")
        edited = checkpoint_fn(requirements, req_path)
        if edited is None:
            halt_md = "# ForgeAI — Cancelled at Human Checkpoint\n\nRequester declined to proceed before agent generation.\n"
            (out / "groundability_report.md").write_text(halt_md, encoding="utf-8")
            return FactoryResult(
                output_dir=out,
                halted=True,
                requirements=requirements,
                groundability=GroundabilityReport(
                    verdict="UNGROUNDABLE",
                    summary="Aborted by requester at human checkpoint.",
                    halted=True,
                ),
                report_markdown=halt_md,
            )
        requirements = edited
        _write_json(req_path, requirements)

    gb_path = out / "groundability_report.json"
    if resume and gb_path.exists():
        notify("Resuming from existing groundability_report.json...")
        groundability = GroundabilityReport.model_validate_json(gb_path.read_text(encoding="utf-8"))
    else:
        notify("Groundability guard: verifying document & tool coverage...")
        groundability = run_groundability_guard(
            requirements,
            docs_path,
            llm,
            strict=strict_groundability,
            embedding_backend=config.embedding_backend,
            embedding_model=config.embedding_model,
        )
        _write_json(gb_path, groundability)
        # Persist updated requirements if partial unsupported items were moved to must_refuse_topics
        _write_json(req_path, requirements)

    if groundability.halted:
        halt_md = "\n".join(
            [
                "# ForgeAI Groundability Guard — HALTED",
                "",
                f"- **Brief:** {requirements.brief}",
                f"- **Verdict:** `{groundability.verdict.value}`",
                f"- **Summary:** {groundability.summary}",
                f"- **Recommendation:** {groundability.recommendation}",
                "",
                "## Unsupported Requests",
                *[f"- {u}" for u in groundability.unsupported_requests],
                "",
                "## Claim Checks",
                *[
                    f"- `{c.claim}` -> **{c.status}** (lexical_coverage={c.lexical_coverage}): {c.notes}"
                    for c in groundability.claim_checks
                ],
            ]
        )
        (out / "groundability_report.md").write_text(halt_md, encoding="utf-8")
        return FactoryResult(
            output_dir=out,
            halted=True,
            requirements=requirements,
            groundability=groundability,
            report_markdown=halt_md,
        )

    draft_path = out / "draft_agent.json"
    eval_path = out / "eval_set.json"
    tourn_path = out / "tournament.json"

    if resume and draft_path.exists():
        notify("Resuming from existing draft_agent.json...")
        draft_agent = AgentDefinition.model_validate_json(draft_path.read_text(encoding="utf-8"))
        candidates = []
    else:
        notify("Agent generator: drafting config, minimal tools, and candidate prompts...")
        draft_agent, candidates = generate_agent_and_candidates(requirements, docs_path, llm)
        _write_json(draft_path, draft_agent)

    if resume and eval_path.exists():
        notify("Resuming from existing eval_set.json...")
        eval_cases = [EvalCase.model_validate(c) for c in json.loads(eval_path.read_text(encoding="utf-8"))]
    else:
        notify("Eval generator: creating >= 20 document-grounded evaluation cases...")
        eval_cases = generate_eval_set(
            requirements,
            docs_path,
            draft_agent.tools,
            llm,
            min_cases=20,
            target_cases=24,
        )
        _write_json(eval_path, eval_cases)

    valid_filenames = {d.filename for d in requirements.document_inventory.documents}

    tournament: Optional[TournamentResult] = None
    if resume and tourn_path.exists():
        notify("Resuming from existing tournament.json...")
        tournament = TournamentResult.model_validate_json(tourn_path.read_text(encoding="utf-8"))
        chosen = next((c for c in tournament.candidates if c.candidate_id == tournament.winner_id), None)
        if chosen is not None:
            draft_agent.system_prompt = chosen.system_prompt
    elif enable_tournament and len(candidates) > 1:
        notify(f"Prompt tournament: evaluating {len(candidates)} candidate prompts...")
        draft_agent, tournament = run_prompt_tournament(
            draft_agent,
            candidates,
            eval_cases,
            valid_filenames,
            llm,
            config,
            full_eval=tournament_full,
        )
        _write_json(tourn_path, tournament)
        _write_json(draft_path, draft_agent)

    notify("Critic-optimizer: running debiased judge + targeted patch loop (up to 3 iters)...")
    final_agent, scorecard, final_execs, final_verdicts = run_critic_optimizer_loop(
        draft_agent,
        eval_cases,
        valid_filenames,
        llm,
        config,
        on_progress=notify,
    )

    _write_json(out / "agent_definition.json", final_agent)
    _write_json(out / "scorecard.json", scorecard)
    _write_json(out / "iteration_log.json", scorecard.iteration_logs)
    _write_json(out / "final_verdicts.json", final_verdicts)

    notify("Reporter: writing honest quality report...")
    report_md = build_honest_report(
        requirements=requirements,
        groundability=groundability,
        agent_def=final_agent,
        scorecard=scorecard,
        eval_cases=eval_cases,
        final_executions=final_execs,
        tournament=tournament,
    )
    (out / "report.md").write_text(report_md, encoding="utf-8")

    return FactoryResult(
        output_dir=out,
        halted=False,
        requirements=requirements,
        groundability=groundability,
        agent_definition=final_agent,
        eval_cases=eval_cases,
        tournament=tournament,
        scorecard=scorecard,
        report_markdown=report_md,
    )
