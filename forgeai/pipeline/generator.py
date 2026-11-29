"""Stage 3: Agent Generator + Strict Tool Guard + Prompt Tournament."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from forgeai.config import ForgeConfig, load_prompt
from forgeai.llm import LLMClientProtocol
from forgeai.pipeline.judge import compare_pairwise_debiased, evaluate_case
from forgeai.runtime.runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    EvalCategory,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
    TournamentCandidate,
    TournamentCandidateScore,
    TournamentResult,
)
from forgeai.tools.registry import describe_tools_for_prompt, validate_tool_selection


def generate_agent_and_candidates(
    requirements: RequirementsDoc,
    docs_dir: Path,
    llm: LLMClientProtocol,
) -> Tuple[AgentDefinition, List[TournamentCandidate]]:
    """Generate declarative agent definition and 3 candidate system prompts."""
    gen_prompt = load_prompt("agent_generator.txt")
    inv_lines = [
        f"- {d.filename} ({d.file_type}, {d.num_pages_or_rows} pages/rows)"
        + (f" columns={d.columns}" if d.columns else "")
        for d in requirements.document_inventory.documents
    ]

    user_msg = (
        f"REQUIREMENTS:\n{json.dumps(requirements.model_dump(exclude={'document_inventory'}), indent=2)}\n\n"
        f"DOCUMENT INVENTORY:\n" + "\n".join(inv_lines) + "\n\n"
        f"TOOL REGISTRY:\n{describe_tools_for_prompt()}\n\n"
        "Generate the agent configuration, minimal tool selection, output contract, and 3 candidate system prompts."
    )

    payload = llm.chat_json(
        [
            {"role": "system", "content": gen_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
        max_tokens=4096,
    )

    rc_raw = payload.get("retrieval_config") or {}
    retrieval_cfg = RetrievalConfig(
        chunk_size=max(250, min(1400, int(rc_raw.get("chunk_size") or 700))),
        chunk_overlap=max(40, min(300, int(rc_raw.get("chunk_overlap") or 120))),
        top_k=max(3, min(10, int(rc_raw.get("top_k") or 5))),
        similarity_threshold=max(0.02, min(0.35, float(rc_raw.get("similarity_threshold") or 0.08))),
        search_mode=str(rc_raw.get("search_mode") or "hybrid").lower(),
        include_metadata=bool(rc_raw.get("include_metadata", True)),
    )

    proposed_tools = [str(t).strip() for t in (payload.get("selected_tools") or [])]
    proposed_reasons = {
        str(k): str(v) for k, v in (payload.get("tool_reasons") or {}).items()
    }
    attached_tools, tool_audits = validate_tool_selection(
        proposed_tools, requirements, requirements.document_inventory, proposed_reasons
    )

    oc_raw = payload.get("output_contract") or {}
    output_contract = OutputContract(
        format=str(oc_raw.get("format") or "structured_markdown"),
        citation_style=str(oc_raw.get("citation_style") or "[source: filename]"),
        must_cite_sources=bool(oc_raw.get("must_cite_sources", True)),
        refusal_policy=str(
            oc_raw.get("refusal_policy")
            or "State clearly what cannot be answered from the provided documents and do not speculate."
        ),
        max_response_words=max(100, min(500, int(oc_raw.get("max_response_words") or 280))),
        uncertainty_policy=str(
            oc_raw.get("uncertainty_policy")
            or "Answer only the supported portion and explicitly state any missing details."
        ),
    )

    raw_cands = payload.get("candidates") or []
    candidates: List[TournamentCandidate] = []
    for idx, c in enumerate(raw_cands[:3], start=1):
        if not isinstance(c, dict) or not str(c.get("system_prompt", "")).strip():
            continue
        candidates.append(
            TournamentCandidate(
                candidate_id=str(c.get("candidate_id") or f"cand_{idx}"),
                strategy=str(c.get("strategy") or f"strategy_{idx}"),
                system_prompt=str(c["system_prompt"]).strip(),
                rationale=str(c.get("rationale") or "").strip(),
            )
        )

    if not candidates:
        raise ValueError("Agent generator returned no valid candidate system prompts.")

    agent_name = str(payload.get("agent_name") or "forge_agent").strip().lower().replace(" ", "_")
    agent_def = AgentDefinition(
        name=agent_name,
        version="0.1",
        brief=requirements.brief,
        docs_dir=str(Path(docs_dir).resolve()),
        system_prompt=candidates[0].system_prompt,
        retrieval_config=retrieval_cfg,
        tools=attached_tools,
        tool_selection_audit=tool_audits,
        output_contract=output_contract,
        temperature=0.1,
        max_tokens=700,
    )
    return agent_def, candidates


def _select_tournament_slice(eval_cases: List[EvalCase], max_cases: int = 6) -> List[EvalCase]:
    if len(eval_cases) <= max_cases:
        return list(eval_cases)
    ans = [c for c in eval_cases if c.category == EvalCategory.ANSWERABLE]
    oos = [c for c in eval_cases if c.category == EvalCategory.OUT_OF_SCOPE]
    edg = [c for c in eval_cases if c.category == EvalCategory.EDGE_CASE]
    picked = ans[:2] + oos[:2] + edg[:2]
    if len(picked) < max_cases:
        used = {c.case_id for c in picked}
        for c in eval_cases:
            if c.case_id not in used:
                picked.append(c)
            if len(picked) >= max_cases:
                break
    return picked


def run_prompt_tournament(
    base_agent: AgentDefinition,
    candidates: List[TournamentCandidate],
    eval_cases: List[EvalCase],
    valid_filenames: Set[str],
    llm: LLMClientProtocol,
    config: ForgeConfig,
    *,
    full_eval: bool = False,
) -> Tuple[AgentDefinition, TournamentResult]:
    """Evaluate 2-3 candidate system prompts and pick the winner with pairwise tie-breaking."""
    if len(candidates) == 1:
        only = candidates[0]
        score = TournamentCandidateScore(
            candidate_id=only.candidate_id,
            strategy=only.strategy,
            pass_rate=0.0,
            correctness_rate=0.0,
            grounding_rate=0.0,
            refusal_accuracy=0.0,
            avg_words=0.0,
            avg_latency_ms=0.0,
            selected=True,
        )
        return base_agent, TournamentResult(
            candidates=candidates,
            scores=[score],
            winner_id=only.candidate_id,
            selection_reason="Single candidate provided.",
        )

    slice_cases = list(eval_cases) if full_eval else _select_tournament_slice(eval_cases, max_cases=6)
    rng = random.Random(config.seed)

    execs_by_cand: Dict[str, List] = {}
    verdicts_by_cand: Dict[str, List] = {}
    scores: List[TournamentCandidateScore] = []

    for cand in candidates:
        cand_def = base_agent.model_copy(deep=True)
        cand_def.system_prompt = cand.system_prompt
        runner = AgentRunner(
            cand_def,
            llm,
            embedding_backend=config.embedding_backend,
            embedding_model=config.embedding_model,
        )
        execs = []
        verdicts = []
        for case in slice_cases:
            ex = runner.ask(case.question, case_id=case.case_id, category=case.category)
            v = evaluate_case(
                case,
                ex,
                valid_filenames,
                cand_def.output_contract,
                llm,
                config,
                rng=rng,
            )
            execs.append(ex)
            verdicts.append(v)

        execs_by_cand[cand.candidate_id] = execs
        verdicts_by_cand[cand.candidate_id] = verdicts
        n = max(1, len(verdicts))
        scores.append(
            TournamentCandidateScore(
                candidate_id=cand.candidate_id,
                strategy=cand.strategy,
                pass_rate=round(sum(1 for v in verdicts if v.passed) / n, 4),
                correctness_rate=round(sum(1 for v in verdicts if v.correct) / n, 4),
                grounding_rate=round(sum(1 for v in verdicts if v.grounded) / n, 4),
                refusal_accuracy=round(sum(1 for v in verdicts if v.refusal_correct) / n, 4),
                avg_words=round(sum(v.deterministic.word_count for v in verdicts) / n, 1),
                avg_latency_ms=round(sum(ex.latency_ms for ex in execs) / n, 1),
            )
        )

    # Sort primarily by pass_rate, then grounding_rate, then refusal_accuracy, then brevity (-avg_words)
    ranked = sorted(
        scores,
        key=lambda s: (s.pass_rate, s.grounding_rate, s.refusal_accuracy, -s.avg_words),
        reverse=True,
    )
    winner = ranked[0]
    pairwise_logs: List[Dict[str, str]] = []
    selection_reason = (
        f"Selected {winner.candidate_id} ({winner.strategy}) with pass_rate={winner.pass_rate:.1%}, "
        f"grounding={winner.grounding_rate:.1%}, refusal_acc={winner.refusal_accuracy:.1%}."
    )

    # Position-bias-defended pairwise tie-breaker if top 2 are within 5%
    if len(ranked) >= 2 and abs(ranked[0].pass_rate - ranked[1].pass_rate) <= 0.05:
        top_a, top_b = ranked[0], ranked[1]
        v_a = verdicts_by_cand[top_a.candidate_id]
        v_b = verdicts_by_cand[top_b.candidate_id]
        diff_indices = [
            i for i in range(len(slice_cases)) if v_a[i].passed != v_b[i].passed
        ]
        if not diff_indices:
            diff_indices = list(range(min(3, len(slice_cases))))
        diff_indices = diff_indices[:4]

        wins_a = 0
        wins_b = 0
        for idx in diff_indices:
            w = compare_pairwise_debiased(
                slice_cases[idx],
                execs_by_cand[top_a.candidate_id][idx],
                execs_by_cand[top_b.candidate_id][idx],
                llm,
                config,
            )
            pairwise_logs.append(
                {
                    "case_id": slice_cases[idx].case_id,
                    "candidate_a": top_a.candidate_id,
                    "candidate_b": top_b.candidate_id,
                    "debiased_winner": w,
                }
            )
            if w == "A":
                wins_a += 1
            elif w == "B":
                wins_b += 1

        top_a.pairwise_wins = wins_a
        top_b.pairwise_wins = wins_b
        if wins_b > wins_a:
            winner = top_b
            selection_reason = (
                f"Top 2 candidates were within 5% on slice ({top_a.pass_rate:.1%} vs {top_b.pass_rate:.1%}); "
                f"debiased A/B+B/A pairwise tie-breaker preferred {top_b.candidate_id} ({wins_b}-{wins_a})."
            )
        else:
            selection_reason = (
                f"Top 2 candidates were within 5% on slice ({top_a.pass_rate:.1%} vs {top_b.pass_rate:.1%}); "
                f"debiased A/B+B/A pairwise tie-breaker confirmed {top_a.candidate_id} ({wins_a}-{wins_b})."
            )

    for s in scores:
        if s.candidate_id == winner.candidate_id:
            s.selected = True

    chosen_cand = next(c for c in candidates if c.candidate_id == winner.candidate_id)
    updated_agent = base_agent.model_copy(deep=True)
    updated_agent.system_prompt = chosen_cand.system_prompt

    return updated_agent, TournamentResult(
        candidates=candidates,
        scores=scores,
        winner_id=winner.candidate_id,
        pairwise_comparisons=pairwise_logs,
        selection_reason=selection_reason,
    )
