"""Stage 7: Honest Quality Reporter - explains final scores, diffs, and what still fails and why."""

from __future__ import annotations

from typing import Dict, List, Optional

from forgeai.schemas import (
    AgentDefinition,
    CaseExecutionResult,
    EvalCase,
    GroundabilityReport,
    RequirementsDoc,
    Scorecard,
    TournamentResult,
)


def build_honest_report(
    requirements: RequirementsDoc,
    groundability: GroundabilityReport,
    agent_def: AgentDefinition,
    scorecard: Scorecard,
    eval_cases: List[EvalCase],
    final_executions: List[CaseExecutionResult],
    tournament: Optional[TournamentResult] = None,
) -> str:
    """Render an honest markdown quality report detailing tool guards, tournament, iterations, and failures."""
    cases_by_id = {c.case_id: c for c in eval_cases}
    execs_by_id = {ex.case_id: ex for ex in final_executions}

    final_it = scorecard.iterations[-1]
    initial_it = scorecard.iterations[0]
    delta_total = final_it.pass_rate - initial_it.pass_rate

    lines: List[str] = [
        f"# ForgeAI Quality Report — `{agent_def.name}`",
        "",
        "## 1. Executive Summary",
        f"- **Brief:** {requirements.brief}",
        f"- **Model:** `{scorecard.model}` | **Judge Model:** `{scorecard.judge_model}`",
        f"- **Intake Mode:** `{requirements.intake_mode}` | **Groundability Verdict:** `{groundability.verdict.value}`",
        f"- **Baseline Pass Rate (Iter 0):** {initial_it.pass_rate:.1%} ({initial_it.passed_cases}/{initial_it.total_cases})",
        f"- **Final Pass Rate (Iter {final_it.iteration}):** {final_it.pass_rate:.1%} ({final_it.passed_cases}/{final_it.total_cases}) ({delta_total:+.1%})",
        f"- **Final Grounding Rate:** {final_it.grounding_rate:.1%} | **Refusal Accuracy:** {final_it.refusal_accuracy:.1%}",
        f"- **Budget Used:** {scorecard.budget.tokens_used:,} / {scorecard.budget.max_tokens:,} tokens | {scorecard.budget.elapsed_sec:.1f}s / {scorecard.budget.max_latency_sec:.1f}s",
        "",
    ]

    if groundability.moved_to_must_refuse:
        lines.extend(
            [
                "## 2. Groundability Guard Actions",
                f"- Summary: {groundability.summary}",
                "- Moved unsupported topics to `must_refuse_topics` so the agent refuses rather than hallucinates:",
            ]
        )
        for item in groundability.moved_to_must_refuse:
            lines.append(f"  - `{item}`")
        lines.append("")
    else:
        lines.extend(
            [
                "## 2. Groundability Guard",
                f"- Verdict: `{groundability.verdict.value}` — {groundability.summary}",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Tool Selection Audit",
            "| Tool | Attached | Guard Override | Reason |",
            "|---|---|---|---|",
        ]
    )
    for audit in agent_def.tool_selection_audit:
        lines.append(
            f"| `{audit.tool_name}` | {'YES' if audit.attached else 'NO'} | {'YES' if audit.guard_override else 'No'} | {audit.reason} |"
        )
    lines.append("")

    if tournament and tournament.scores:
        lines.extend(
            [
                "## 4. Prompt Tournament Comparison",
                f"- **Winner:** `{tournament.winner_id}` — {tournament.selection_reason}",
                "",
                "| Candidate | Strategy | Pass Rate | Correctness | Grounding | Refusal Acc | Avg Words | Selected |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for sc in tournament.scores:
            lines.append(
                f"| `{sc.candidate_id}` | `{sc.strategy}` | {sc.pass_rate:.1%} | {sc.correctness_rate:.1%} | "
                f"{sc.grounding_rate:.1%} | {sc.refusal_accuracy:.1%} | {sc.avg_words:.0f} | "
                f"{'**WINNER**' if sc.selected else ''} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 5. Per-Iteration Scorecard",
            "| Iter | Pass Rate | Answerable | Out-of-Scope | Edge Case | Grounding | Refusal Acc | Tokens | Failure Breakdown |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for it in scorecard.iterations:
        fb = ", ".join(f"{k}:{v}" for k, v in sorted(it.failure_breakdown.items())) or "none"
        lines.append(
            f"| {it.iteration} | {it.pass_rate:.1%} ({it.passed_cases}/{it.total_cases}) | "
            f"{it.answerable_pass_rate:.1%} | {it.out_of_scope_pass_rate:.1%} | {it.edge_case_pass_rate:.1%} | "
            f"{it.grounding_rate:.1%} | {it.refusal_accuracy:.1%} | {it.tokens_used:,} | {fb} |"
        )
    lines.append("")

    lines.append("## 6. Critic–Optimizer Change Log")
    if not scorecard.iteration_logs:
        lines.append("- No optimization iterations were required.")
    else:
        for log in scorecard.iteration_logs:
            status_tag = " [ROLLED BACK]" if log.rolled_back else ""
            lines.append(
                f"### Iteration {log.iteration}{status_tag} ({log.score_before:.1%} -> {log.score_after:.1%})"
            )
            for p in log.patches:
                lines.append(
                    f"- **{p.target_component}**: {p.what_changed}\n"
                    f"  - *Why:* {p.why}\n"
                    f"  - *Failures addressed:* {', '.join(p.failures_addressed) or 'N/A'}"
                )
                if p.prompt_diff:
                    lines.append("  ```diff\n" + p.prompt_diff + "\n  ```")
            if log.stop_reason:
                lines.append(f"- *Stop note:* {log.stop_reason}")
            lines.append("")

    lines.append("## 7. What Still Fails and Why (Honest Failure Analysis)")
    if not scorecard.remaining_failures:
        lines.append(
            "- 0 failures recorded on the generated eval suite. Note: eval pass rate reflects coverage of the "
            f"{final_it.total_cases} auto-generated cases and does not guarantee zero defects on unseen queries."
        )
    else:
        lines.append(
            f"{len(scorecard.remaining_failures)} of {final_it.total_cases} cases still fail after optimization:"
        )
        lines.append("")
        for v in scorecard.remaining_failures:
            case = cases_by_id.get(v.case_id)
            ex = execs_by_id.get(v.case_id)
            q_text = case.question if case else v.case_id
            ans_preview = (ex.answer[:220].replace("\n", " ") + "...") if ex and len(ex.answer) > 220 else (ex.answer.replace("\n", " ") if ex else "")
            lines.append(f"### `{v.case_id}` — `{v.failure_category.value}` (`{v.category.value}`)")
            lines.append(f"- **Question:** {q_text}")
            lines.append(
                f"- **Scores:** grounded={v.grounded}, correct={v.correct}, refusal_correct={v.refusal_correct}"
            )
            lines.append(f"- **Root Cause:** {v.reason or 'Failed verification check.'}")
            if v.unsupported_claims:
                lines.append(f"- **Unsupported Claims:** {'; '.join(v.unsupported_claims)}")
            if ans_preview:
                lines.append(f"- **Agent Response Excerpt:** {ans_preview}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"
