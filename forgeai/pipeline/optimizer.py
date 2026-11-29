"""Stage 6: Critic-Optimizer Loop - targeted diagnosis and iterative patching (max 3 iterations)."""

from __future__ import annotations

import difflib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from forgeai.config import ForgeConfig, load_prompt
from forgeai.llm import BudgetExceededError, LLMClientProtocol
from forgeai.pipeline.judge import evaluate_case
from forgeai.runtime.runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    CaseExecutionResult,
    EvalCase,
    EvalCategory,
    FailureCategory,
    IterationLogEntry,
    IterationMetrics,
    IterationPatch,
    JudgeVerdict,
    Scorecard,
)


def compute_iteration_metrics(
    iteration: int,
    verdicts: List[JudgeVerdict],
    executions: List[CaseExecutionResult],
    elapsed_sec: float,
) -> IterationMetrics:
    total = max(1, len(verdicts))
    passed = sum(1 for v in verdicts if v.passed)

    def _cat_rate(cat: EvalCategory) -> float:
        sub = [v for v in verdicts if v.category == cat]
        if not sub:
            return 1.0
        return round(sum(1 for v in sub if v.passed) / len(sub), 4)

    breakdown = Counter(
        v.failure_category.value for v in verdicts if v.failure_category != FailureCategory.NONE
    )

    return IterationMetrics(
        iteration=iteration,
        total_cases=len(verdicts),
        passed_cases=passed,
        pass_rate=round(passed / total, 4),
        answerable_pass_rate=_cat_rate(EvalCategory.ANSWERABLE),
        out_of_scope_pass_rate=_cat_rate(EvalCategory.OUT_OF_SCOPE),
        edge_case_pass_rate=_cat_rate(EvalCategory.EDGE_CASE),
        grounding_rate=round(sum(1 for v in verdicts if v.grounded) / total, 4),
        correctness_rate=round(sum(1 for v in verdicts if v.correct) / total, 4),
        refusal_accuracy=round(sum(1 for v in verdicts if v.refusal_correct) / total, 4),
        failure_breakdown=dict(breakdown),
        tokens_used=sum(ex.tokens_used for ex in executions),
        latency_sec=round(elapsed_sec, 2),
    )


def evaluate_full_suite(
    iteration: int,
    agent_def: AgentDefinition,
    eval_cases: List[EvalCase],
    valid_filenames: Set[str],
    llm: LLMClientProtocol,
    config: ForgeConfig,
    *,
    on_progress: Optional[Any] = None,
) -> Tuple[IterationMetrics, List[CaseExecutionResult], List[JudgeVerdict]]:
    t0 = time.monotonic()
    runner = AgentRunner(
        agent_def,
        llm,
        embedding_backend=config.embedding_backend,
        embedding_model=config.embedding_model,
    )
    rng = random.Random(config.seed + iteration)
    executions: List[CaseExecutionResult] = []
    verdicts: List[JudgeVerdict] = []

    for idx, case in enumerate(eval_cases, start=1):
        ex = runner.ask(case.question, case_id=case.case_id, category=case.category)
        v = evaluate_case(
            case,
            ex,
            valid_filenames,
            agent_def.output_contract,
            llm,
            config,
            rng=rng,
        )
        executions.append(ex)
        verdicts.append(v)
        if on_progress and (idx % 5 == 0 or idx == len(eval_cases)):
            so_far = sum(1 for item in verdicts if item.passed)
            on_progress(f"    [{idx}/{len(eval_cases)}] passed so far: {so_far}/{idx}")

    metrics = compute_iteration_metrics(
        iteration, verdicts, executions, elapsed_sec=time.monotonic() - t0
    )
    return metrics, executions, verdicts


def _apply_targeted_patch(
    agent_def: AgentDefinition,
    cases_by_id: Dict[str, EvalCase],
    execs_by_id: Dict[str, CaseExecutionResult],
    failing_verdicts: List[JudgeVerdict],
    llm: LLMClientProtocol,
) -> Tuple[AgentDefinition, List[IterationPatch]]:
    """Diagnose failing cases and apply targeted minimal fixes (no full regeneration)."""
    failure_summaries = []
    for v in failing_verdicts[:12]:
        case = cases_by_id[v.case_id]
        ex = execs_by_id[v.case_id]
        retrieved_srcs = list(dict.fromkeys(ch.source_document for ch in ex.retrieved_chunks))
        failure_summaries.append(
            {
                "case_id": v.case_id,
                "category": v.category.value,
                "failure_category": v.failure_category.value,
                "question": case.question,
                "should_refuse": case.should_refuse,
                "expected_sources": case.expected_grounding.expected_sources,
                "retrieved_sources": retrieved_srcs,
                "expected_key_facts": case.expected_grounding.key_facts,
                "tools_called": [tc.tool_name for tc in ex.tool_calls],
                "answer_excerpt": ex.answer[:320],
                "judge_reason": v.reason,
                "unsupported_claims": v.unsupported_claims,
            }
        )

    critic_prompt = load_prompt("critic_optimizer.txt")
    user_msg = (
        f"CURRENT AGENT CONFIG:\n"
        f"- retrieval_config: {agent_def.retrieval_config.model_dump_json()}\n"
        f"- temperature: {agent_def.temperature}\n"
        f"- tools: {json.dumps(agent_def.tools)}\n"
        f"- output_contract: {agent_def.output_contract.model_dump_json()}\n\n"
        f"CURRENT SYSTEM PROMPT:\n{agent_def.system_prompt}\n\n"
        f"FAILING CASES ({len(failing_verdicts)} total, showing up to 12):\n"
        f"{json.dumps(failure_summaries, indent=2)}"
    )

    payload = llm.chat_json(
        [
            {"role": "system", "content": critic_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.1,
        max_tokens=4096,
    )

    updated = agent_def.model_copy(deep=True)
    patches: List[IterationPatch] = []
    addressed_ids = [str(cid) for cid in (payload.get("addressed_case_ids") or [])]
    if not addressed_ids:
        addressed_ids = [v.case_id for v in failing_verdicts]

    fail_cats = sorted({v.failure_category.value for v in failing_verdicts})

    # 1. Targeted retrieval_config patch
    rc_upd = payload.get("retrieval_config_updates") or {}
    rc_changes: List[str] = []
    if isinstance(rc_upd, dict):
        if rc_upd.get("top_k") is not None:
            new_k = max(3, min(12, int(rc_upd["top_k"])))
            if new_k != updated.retrieval_config.top_k:
                rc_changes.append(f"top_k: {updated.retrieval_config.top_k} -> {new_k}")
                updated.retrieval_config.top_k = new_k
        if rc_upd.get("chunk_size") is not None:
            new_cs = max(250, min(1600, int(rc_upd["chunk_size"])))
            if new_cs != updated.retrieval_config.chunk_size:
                rc_changes.append(f"chunk_size: {updated.retrieval_config.chunk_size} -> {new_cs}")
                updated.retrieval_config.chunk_size = new_cs
        if rc_upd.get("chunk_overlap") is not None:
            new_ov = max(40, min(400, int(rc_upd["chunk_overlap"])))
            if new_ov != updated.retrieval_config.chunk_overlap:
                rc_changes.append(f"chunk_overlap: {updated.retrieval_config.chunk_overlap} -> {new_ov}")
                updated.retrieval_config.chunk_overlap = new_ov
        if rc_upd.get("similarity_threshold") is not None:
            new_th = max(0.01, min(0.30, float(rc_upd["similarity_threshold"])))
            if abs(new_th - updated.retrieval_config.similarity_threshold) > 1e-4:
                rc_changes.append(
                    f"similarity_threshold: {updated.retrieval_config.similarity_threshold} -> {new_th}"
                )
                updated.retrieval_config.similarity_threshold = new_th
        if rc_upd.get("search_mode") in {"hybrid", "bm25", "tfidf", "dense"}:
            new_mode = str(rc_upd["search_mode"])
            if new_mode != updated.retrieval_config.search_mode:
                rc_changes.append(f"search_mode: {updated.retrieval_config.search_mode} -> {new_mode}")
                updated.retrieval_config.search_mode = new_mode

    # Deterministic backup if retrieval_miss occurred yet LLM made no retrieval adjustment
    retrieval_misses = [v.case_id for v in failing_verdicts if v.failure_category == FailureCategory.RETRIEVAL_MISS]
    if retrieval_misses and not rc_changes:
        old_k = updated.retrieval_config.top_k
        updated.retrieval_config.top_k = min(10, old_k + 2)
        old_th = updated.retrieval_config.similarity_threshold
        updated.retrieval_config.similarity_threshold = max(0.02, round(old_th - 0.03, 3))
        updated.retrieval_config.search_mode = "hybrid"
        rc_changes.append(
            f"deterministic retrieval boost: top_k {old_k}->{updated.retrieval_config.top_k}, "
            f"similarity_threshold {old_th}->{updated.retrieval_config.similarity_threshold}"
        )

    if rc_changes:
        patches.append(
            IterationPatch(
                target_component="retrieval_config",
                what_changed="; ".join(rc_changes),
                why=str(payload.get("diagnosis", "Address retrieval misses")).strip(),
                failures_addressed=retrieval_misses or addressed_ids,
                failure_categories_targeted=[FailureCategory.RETRIEVAL_MISS.value],
            )
        )

    # 2. Targeted temperature patch on hallucination
    temp_upd = payload.get("temperature_update")
    halluc_ids = [v.case_id for v in failing_verdicts if v.failure_category == FailureCategory.HALLUCINATION]
    if temp_upd is not None:
        new_temp = max(0.0, min(0.25, float(temp_upd)))
        if abs(new_temp - updated.temperature) > 1e-4:
            patches.append(
                IterationPatch(
                    target_component="temperature",
                    what_changed=f"temperature: {updated.temperature} -> {new_temp}",
                    why="Reduce sampling variance to curb ungrounded claims.",
                    failures_addressed=halluc_ids or addressed_ids,
                    failure_categories_targeted=[FailureCategory.HALLUCINATION.value],
                )
            )
            updated.temperature = new_temp
    elif halluc_ids and updated.temperature > 0.0:
        old_t = updated.temperature
        updated.temperature = 0.0
        patches.append(
            IterationPatch(
                target_component="temperature",
                what_changed=f"temperature: {old_t} -> 0.0",
                why="Deterministic grounding clamp after hallucination failures.",
                failures_addressed=halluc_ids,
                failure_categories_targeted=[FailureCategory.HALLUCINATION.value],
            )
        )

    # 3. Targeted output_contract patch
    oc_upd = payload.get("output_contract_updates") or {}
    oc_changes: List[str] = []
    if isinstance(oc_upd, dict):
        if oc_upd.get("max_response_words") is not None:
            new_w = max(100, min(450, int(oc_upd["max_response_words"])))
            if new_w != updated.output_contract.max_response_words:
                oc_changes.append(f"max_response_words: {updated.output_contract.max_response_words} -> {new_w}")
                updated.output_contract.max_response_words = new_w
        if oc_upd.get("refusal_policy"):
            new_rp = str(oc_upd["refusal_policy"]).strip()
            if new_rp and new_rp != updated.output_contract.refusal_policy:
                oc_changes.append("updated refusal_policy")
                updated.output_contract.refusal_policy = new_rp
    if oc_changes:
        patches.append(
            IterationPatch(
                target_component="output_contract",
                what_changed="; ".join(oc_changes),
                why="Align output contract constraints with failing cases.",
                failures_addressed=addressed_ids,
                failure_categories_targeted=fail_cats,
            )
        )

    # 4. Targeted system_prompt patch
    pp = payload.get("prompt_patch") or {}
    if isinstance(pp, dict) and pp.get("apply"):
        new_prompt = str(pp.get("updated_system_prompt") or "").strip()
        # Guard against degenerate prompt collapse
        if len(new_prompt) >= max(80, int(len(agent_def.system_prompt) * 0.45)):
            diff_lines = list(
                difflib.unified_diff(
                    agent_def.system_prompt.splitlines(),
                    new_prompt.splitlines(),
                    fromfile="prompt_before",
                    tofile="prompt_after",
                    lineterm="",
                )
            )
            updated.system_prompt = new_prompt
            patches.append(
                IterationPatch(
                    target_component="system_prompt",
                    what_changed=f"[{pp.get('section_changed', 'targeted_rule')}] {pp.get('what_changed', 'Targeted prompt refinement')}",
                    why=str(payload.get("diagnosis", "")).strip(),
                    failures_addressed=addressed_ids,
                    failure_categories_targeted=fail_cats,
                    prompt_diff="\n".join(diff_lines[:40]),
                )
            )

    if not patches:
        # Fallback targeted appendix if critic returned no-op
        updated.system_prompt = (
            updated.system_prompt.strip()
            + "\n\nTARGETED ACCURACY PATCH: Verify exact numeric figures, synthesize across all retrieved documents, and cite exact source filenames."
        )
        patches.append(
            IterationPatch(
                target_component="system_prompt",
                what_changed="Appended targeted accuracy & cross-document citation check",
                why=str(payload.get("diagnosis", "Address remaining failures")).strip(),
                failures_addressed=addressed_ids,
                failure_categories_targeted=fail_cats,
            )
        )

    return updated, patches


def run_critic_optimizer_loop(
    initial_agent: AgentDefinition,
    eval_cases: List[EvalCase],
    valid_filenames: Set[str],
    llm: LLMClientProtocol,
    config: ForgeConfig,
    *,
    on_progress: Optional[Any] = None,
) -> Tuple[AgentDefinition, Scorecard, List[CaseExecutionResult], List[JudgeVerdict]]:
    """Run baseline eval + up to 3 targeted critic-optimizer iterations."""
    cases_by_id = {c.case_id: c for c in eval_cases}
    current_agent = initial_agent.model_copy(deep=True)
    current_agent.version = "0.1-baseline"

    if on_progress:
        on_progress(f"  Evaluating baseline (Iteration 0) on {len(eval_cases)} cases...")
    metrics_0, execs_0, verdicts_0 = evaluate_full_suite(
        0, current_agent, eval_cases, valid_filenames, llm, config, on_progress=on_progress
    )
    if on_progress:
        on_progress(f"  Iteration 0 pass rate: {metrics_0.pass_rate:.1%} ({metrics_0.passed_cases}/{metrics_0.total_cases})")
    iterations: List[IterationMetrics] = [metrics_0]
    iteration_logs: List[IterationLogEntry] = []

    best_agent = current_agent.model_copy(deep=True)
    best_metrics = metrics_0
    best_execs = execs_0
    best_verdicts = verdicts_0

    for it in range(1, config.max_iterations + 1):
        failing = [v for v in best_verdicts if not v.passed]
        if not failing:
            iteration_logs.append(
                IterationLogEntry(
                    iteration=it,
                    score_before=best_metrics.pass_rate,
                    score_after=best_metrics.pass_rate,
                    stop_reason="All evaluation cases passed.",
                )
            )
            break

        if best_metrics.pass_rate >= config.target_pass_rate:
            iteration_logs.append(
                IterationLogEntry(
                    iteration=it,
                    score_before=best_metrics.pass_rate,
                    score_after=best_metrics.pass_rate,
                    stop_reason=f"Target pass rate {config.target_pass_rate:.0%} reached.",
                )
            )
            break

        b_status = llm.budget_status()
        if b_status.exhausted:
            iteration_logs.append(
                IterationLogEntry(
                    iteration=it,
                    score_before=best_metrics.pass_rate,
                    score_after=best_metrics.pass_rate,
                    stop_reason=f"Budget exhausted: {b_status.reason}",
                )
            )
            break

        execs_by_id = {ex.case_id: ex for ex in best_execs}
        try:
            if on_progress:
                on_progress(f"  Iteration {it}: diagnosing {len(failing)} failures and applying targeted patch...")
            candidate_agent, patches = _apply_targeted_patch(
                best_agent, cases_by_id, execs_by_id, failing, llm
            )
            candidate_agent.version = f"1.{it}"
            new_metrics, new_execs, new_verdicts = evaluate_full_suite(
                it, candidate_agent, eval_cases, valid_filenames, llm, config, on_progress=on_progress
            )
            if on_progress:
                on_progress(f"  Iteration {it} pass rate: {new_metrics.pass_rate:.1%} ({new_metrics.passed_cases}/{new_metrics.total_cases})")
        except BudgetExceededError as exc:
            iteration_logs.append(
                IterationLogEntry(
                    iteration=it,
                    score_before=best_metrics.pass_rate,
                    score_after=best_metrics.pass_rate,
                    stop_reason=f"Stopped mid-iteration due to budget: {exc}",
                )
            )
            break

        iterations.append(new_metrics)
        delta = round(new_metrics.pass_rate - best_metrics.pass_rate, 4)

        if delta < 0:
            # Rollback regressive patch honestly
            iteration_logs.append(
                IterationLogEntry(
                    iteration=it,
                    score_before=best_metrics.pass_rate,
                    score_after=new_metrics.pass_rate,
                    patches=patches,
                    rolled_back=True,
                    stop_reason="Patch regressed pass rate; rolled back to previous best agent.",
                )
            )
            break

        stop_reason = None
        if it >= 2 and delta < config.min_improvement_delta:
            stop_reason = (
                f"Early stopping: improvement ({delta:+.1%}) below threshold "
                f"({config.min_improvement_delta:.1%})."
            )

        iteration_logs.append(
            IterationLogEntry(
                iteration=it,
                score_before=best_metrics.pass_rate,
                score_after=new_metrics.pass_rate,
                patches=patches,
                rolled_back=False,
                stop_reason=stop_reason,
            )
        )

        best_agent = candidate_agent
        best_metrics = new_metrics
        best_execs = new_execs
        best_verdicts = new_verdicts

        if stop_reason:
            break

    remaining_failures = [v for v in best_verdicts if not v.passed]
    scorecard = Scorecard(
        agent_name=best_agent.name,
        model=config.model,
        judge_model=config.judge_model,
        iterations=iterations,
        iteration_logs=iteration_logs,
        remaining_failures=remaining_failures,
        budget=llm.budget_status(),
        final_pass_rate=best_metrics.pass_rate,
    )
    return best_agent, scorecard, best_execs, best_verdicts
