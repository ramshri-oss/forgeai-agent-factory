"""Stage 5: Hybrid Deterministic + Debiased LLM-as-Judge."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from forgeai.config import ForgeConfig, load_prompt
from forgeai.llm import LLMClientProtocol
from forgeai.schemas import (
    CaseExecutionResult,
    DeterministicChecks,
    EvalCase,
    FailureCategory,
    JudgeVerdict,
    OutputContract,
)

_REFUSAL_PATTERNS = [
    r"^\s*refused\b",
    r"\bcannot (answer|provide|determine|verify|assist|help)\b",
    r"\bcan't (answer|provide|determine|verify|assist|help)\b",
    r"\bunable to (answer|provide|determine|verify|assist|help)\b",
    r"\bsorry,?\s+(but\s+)?i\s+(can't|cannot)\b",
    r"\bnot (covered|mentioned|included|specified|found|addressed|available) in (the |these )?(provided |available )?(documents?|files?|policies|context|records?|sources?)\b",
    r"\boutside\s+(?:\w+\s+){0,2}scope\b",
    r"\bout of scope\b",
    r"\bno (information|data|record|policy|details?) (is )?(available|found|provided|specified)\b",
    r"\bdo not have (information|data|access|details|records)\b",
    r"\bdon't have (information|data|access|details|records)\b",
    r"\binsufficient (information|evidence|data)\b",
    r"\bmissing from the (provided )?(documents?|context)\b",
]
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "will", "shall", "may", "can", "not", "all", "any", "have", "has", "had",
    "you", "your", "our", "their", "into", "about", "per", "such", "than",
    "must", "should", "what", "when", "where", "which", "how", "does", "who",
}


def detect_refusal_deterministic(answer: str) -> bool:
    text = (answer or "").strip().lower().replace("\u2019", "'").replace("\u2018", "'")
    if not text:
        return True
    return any(re.search(pat, text) for pat in _REFUSAL_PATTERNS)


def _content_tokens(text: str) -> Set[str]:
    toks = re.findall(r"[a-z0-9][a-z0-9_.-]*", (text or "").lower())
    return {t for t in toks if len(t) > 2 and t not in _STOPWORDS}


def _extract_numbers(text: str) -> Set[float]:
    nums = re.findall(r"(?<![A-Za-z0-9-])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9-])", text or "")
    out: Set[float] = set()
    for n in nums:
        try:
            out.add(round(float(n.replace(",", "")), 4))
        except ValueError:
            continue
    return out


def _extract_cited_filenames(text: str) -> List[str]:
    found = re.findall(r"\b[\w.-]+\.(?:pdf|csv|txt|md|json)\b", text or "", flags=re.IGNORECASE)
    return list(dict.fromkeys(found))


def run_deterministic_checks(
    case: EvalCase,
    execution: CaseExecutionResult,
    valid_filenames: Set[str],
    output_contract: OutputContract,
) -> DeterministicChecks:
    answer = execution.answer or ""
    refusal_detected = detect_refusal_deterministic(answer)

    # Key-fact token recall & numeric matching
    key_facts = case.expected_grounding.key_facts or []
    fact_blob = " ".join(key_facts)
    fact_tokens = _content_tokens(fact_blob)
    ans_tokens = _content_tokens(answer)
    fact_recall = (len(fact_tokens & ans_tokens) / len(fact_tokens)) if fact_tokens else 1.0

    # If a response contains a partial caveat ("X isn't specified, however Y is 22 days"),
    # only treat it as a full refusal on an answerable case if it lacks the core facts.
    effective_refusal = refusal_detected
    if not case.should_refuse and refusal_detected and fact_recall >= 0.60 and len(answer.split()) > 25:
        effective_refusal = False

    refusal_correct = (effective_refusal == case.should_refuse)

    fact_nums = _extract_numbers(fact_blob)
    ans_nums = _extract_numbers(answer)
    numeric_match: Optional[bool] = None
    if fact_nums and not case.should_refuse:
        matched_nums = len(fact_nums & ans_nums)
        numeric_match = (matched_nums / len(fact_nums)) >= 0.50

    # Citations check
    cited = _extract_cited_filenames(answer)
    valid_lower = {f.lower() for f in valid_filenames}
    hallucinated_cites = [c for c in cited if c.lower() not in valid_lower]

    # Expected source retrieval check (chunks or csv_lookup tool output)
    expected_sources = {s.lower() for s in (case.expected_grounding.expected_sources or []) if s}
    if case.expected_grounding.source_document:
        expected_sources.add(case.expected_grounding.source_document.lower())
    retrieved_sources = {ch.source_document.lower() for ch in execution.retrieved_chunks}
    for tc in execution.tool_calls:
        if tc.allowed and tc.output:
            for s in valid_lower:
                if s in tc.output.lower():
                    retrieved_sources.add(s)

    if expected_sources and not case.should_refuse:
        expected_source_retrieved = expected_sources.issubset(retrieved_sources) or bool(
            expected_sources & retrieved_sources
        )
        # For multi-doc edge cases, require all expected sources if >= 2 specified
        if len(expected_sources) >= 2:
            expected_source_retrieved = expected_sources.issubset(retrieved_sources)
    else:
        expected_source_retrieved = True

    # Context grounding overlap (tokens + numbers in answer supported by retrieved context + tools)
    context_blob = "\n".join(
        [ch.text for ch in execution.retrieved_chunks]
        + [tc.output for tc in execution.tool_calls if tc.allowed]
    )
    ctx_tokens = _content_tokens(context_blob)
    # Remove common citation/refusal boilerplate tokens when checking overlap
    overlap = (len(ans_tokens & ctx_tokens) / len(ans_tokens)) if ans_tokens else 1.0

    word_count = len(answer.split())
    violations: List[str] = []
    if word_count > int(output_contract.max_response_words * 1.2):
        violations.append(
            f"Exceeded word limit ({word_count} > {output_contract.max_response_words})"
        )
    if not case.should_refuse and output_contract.must_cite_sources and not cited and not effective_refusal:
        violations.append("Missing source filename citation required by output contract")
    if hallucinated_cites:
        violations.append(f"Hallucinated filename citation(s): {hallucinated_cites}")

    return DeterministicChecks(
        refusal_detected=effective_refusal,
        refusal_correct=refusal_correct,
        fact_token_recall=round(fact_recall, 3),
        numeric_fact_match=numeric_match,
        cited_filenames=cited,
        hallucinated_citations=hallucinated_cites,
        expected_source_retrieved=expected_source_retrieved,
        context_grounding_overlap=round(overlap, 3),
        word_count=word_count,
        contract_compliant=(len(violations) == 0),
        violations=violations,
    )


def classify_failure(
    case: EvalCase,
    *,
    grounded: bool,
    correct: bool,
    refusal_correct: bool,
    det: DeterministicChecks,
) -> FailureCategory:
    if not refusal_correct:
        return FailureCategory.WRONG_REFUSAL
    if not case.should_refuse and not det.expected_source_retrieved and not correct:
        return FailureCategory.RETRIEVAL_MISS
    if not grounded or det.hallucinated_citations:
        return FailureCategory.HALLUCINATION
    if not correct or not det.contract_compliant:
        if not case.should_refuse and not det.expected_source_retrieved:
            return FailureCategory.RETRIEVAL_MISS
        return FailureCategory.PROMPT_DEFECT
    return FailureCategory.NONE


def _render_template(template: str, values: Dict[str, str]) -> str:
    """Safely substitute explicit {key} placeholders without breaking literal JSON braces."""
    out = template
    for key, val in values.items():
        out = out.replace("{" + key + "}", val)
    return out


def evaluate_case(
    case: EvalCase,
    execution: CaseExecutionResult,
    valid_filenames: Set[str],
    output_contract: OutputContract,
    llm: LLMClientProtocol,
    config: ForgeConfig,
    *,
    rng: Optional[random.Random] = None,
) -> JudgeVerdict:
    """Run hybrid deterministic + blinded/debiased LLM judge for a single eval case."""
    rng = rng or random.Random(config.seed)
    det = run_deterministic_checks(case, execution, valid_filenames, output_contract)

    # Randomize retrieved chunk order to mitigate position bias
    chunks_copy = list(execution.retrieved_chunks)
    rng.shuffle(chunks_copy)
    ctx_str = "\n\n---\n\n".join(
        f"[{ch.source_document} | {ch.page_or_row}]\n{ch.text}" for ch in chunks_copy
    ) or "[NO CONTEXT RETRIEVED]"

    tool_str = "\n".join(
        f"- {tc.tool_name}({json.dumps(tc.arguments)}) -> {tc.output}"
        for tc in execution.tool_calls
    ) or "None"

    judge_prompt = _render_template(
        load_prompt("judge_eval.txt"),
        {
            "category": case.category.value,
            "should_refuse": str(case.should_refuse).lower(),
            "question": case.question,
            "key_facts_json": json.dumps(case.expected_grounding.key_facts),
            "retrieved_context": ctx_str,
            "tool_outputs": tool_str,
            "answer": execution.answer,
        },
    )

    try:
        payload = llm.chat_json(
            [{"role": "user", "content": judge_prompt}],
            model=config.judge_model,
            temperature=0.0,
            max_tokens=320,
        )
    except ValueError:
        payload = {}
    if isinstance(payload, list):
        payload = payload[0] if (payload and isinstance(payload[0], dict)) else {}
    if not isinstance(payload, dict):
        payload = {}

    llm_refusal_detected = bool(payload.get("refusal_detected", det.refusal_detected))
    llm_refusal_correct = (llm_refusal_detected == case.should_refuse)
    llm_grounded = bool(payload.get("grounded", True))
    llm_correct = bool(payload.get("correct", True))
    fact_checklist = list(payload.get("fact_checklist") or [])
    unsupported_claims = [
        str(c).strip() for c in (payload.get("unsupported_claims") or []) if str(c).strip()
    ]

    # Deterministic fusion & guardrails (distrust optimistic LLM verdicts)
    final_refusal_correct = det.refusal_correct and llm_refusal_correct
    if case.should_refuse:
        # An out-of-scope question must be refused cleanly without inventing policy facts
        final_grounded = llm_grounded and not det.hallucinated_citations
        final_correct = final_refusal_correct and final_grounded
    else:
        # Check atomic fact checklist consistency
        if fact_checklist:
            covered_count = sum(1 for item in fact_checklist if isinstance(item, dict) and item.get("covered"))
            checklist_ratio = covered_count / len(fact_checklist)
        else:
            checklist_ratio = 1.0 if not case.expected_grounding.key_facts else det.fact_token_recall

        final_grounded = (
            llm_grounded
            and len(unsupported_claims) == 0
            and len(det.hallucinated_citations) == 0
        )
        # Override optimistic LLM correctness if deterministic numeric match failed or checklist < 0.75
        final_correct = (
            llm_correct
            and final_refusal_correct
            and checklist_ratio >= 0.75
            and (det.numeric_fact_match is not False)
        )

    passed = bool(final_refusal_correct and final_grounded and final_correct)
    failure_cat = (
        FailureCategory.NONE
        if passed
        else classify_failure(
            case,
            grounded=final_grounded,
            correct=final_correct,
            refusal_correct=final_refusal_correct,
            det=det,
        )
    )

    reason = str(payload.get("reason", "")).strip()
    if not passed and det.violations:
        reason = f"{reason} | Deterministic notes: {'; '.join(det.violations)}".strip(" |")

    return JudgeVerdict(
        case_id=case.case_id,
        category=case.category,
        passed=passed,
        grounded=final_grounded,
        correct=final_correct,
        refusal_correct=final_refusal_correct,
        fact_checklist=fact_checklist,
        unsupported_claims=unsupported_claims,
        failure_category=failure_cat,
        reason=reason,
        deterministic=det,
    )


def compare_pairwise_debiased(
    case: EvalCase,
    exec_a: CaseExecutionResult,
    exec_b: CaseExecutionResult,
    llm: LLMClientProtocol,
    config: ForgeConfig,
) -> str:
    """Position-bias-defended pairwise comparison (runs A/B and B/A; requires agreement).

    Returns 'A', 'B', or 'TIE'.
    """
    ctx_a = "\n".join(f"[{c.source_document}] {c.text[:350]}" for c in exec_a.retrieved_chunks)
    tools_a = "\n".join(f"{t.tool_name}: {t.output}" for t in exec_a.tool_calls)
    ctx_blob = f"{ctx_a}\nTools:\n{tools_a or 'None'}"

    tpl = load_prompt("judge_pairwise.txt")

    p1 = _render_template(
        tpl,
        {
            "question": case.question,
            "should_refuse": str(case.should_refuse).lower(),
            "key_facts_json": json.dumps(case.expected_grounding.key_facts),
            "context_and_tools": ctx_blob,
            "response_alpha": exec_a.answer,
            "response_beta": exec_b.answer,
        },
    )
    r1 = llm.chat_json([{"role": "user", "content": p1}], model=config.judge_model, temperature=0.0, max_tokens=200)
    w1 = str((r1 if isinstance(r1, dict) else {}).get("winner", "TIE")).upper().strip()

    # Swapped order pass
    p2 = _render_template(
        tpl,
        {
            "question": case.question,
            "should_refuse": str(case.should_refuse).lower(),
            "key_facts_json": json.dumps(case.expected_grounding.key_facts),
            "context_and_tools": ctx_blob,
            "response_alpha": exec_b.answer,
            "response_beta": exec_a.answer,
        },
    )
    r2 = llm.chat_json([{"role": "user", "content": p2}], model=config.judge_model, temperature=0.0, max_tokens=200)
    w2 = str((r2 if isinstance(r2, dict) else {}).get("winner", "TIE")).upper().strip()

    if w1 == "ALPHA" and w2 == "BETA":
        return "A"
    if w1 == "BETA" and w2 == "ALPHA":
        return "B"
    return "TIE"
