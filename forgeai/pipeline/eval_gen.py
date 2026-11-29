"""Stage 4: Eval Generator - auto-creates >=20 grounded eval cases from the document folder."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

from forgeai.config import load_prompt
from forgeai.ingestion.loader import chunk_sections, list_supported_files, load_document_sections
from forgeai.llm import LLMClientProtocol
from forgeai.schemas import EvalCase, EvalCategory, ExpectedGrounding, RequirementsDoc


def _sample_diverse_excerpts(docs_dir: Path, max_excerpts: int = 18) -> str:
    sections = load_document_sections(docs_dir)
    chunks = chunk_sections(sections, chunk_size=850, chunk_overlap=80)
    by_doc: Dict[str, List] = defaultdict(list)
    for ch in chunks:
        by_doc[ch.source_document].append(ch)

    selected = []
    doc_names = sorted(by_doc.keys())
    idx = 0
    while len(selected) < max_excerpts and doc_names:
        progressed = False
        for name in doc_names:
            bucket = by_doc[name]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= max_excerpts:
                    break
        if not progressed:
            break
        idx += 1

    blocks = []
    for ch in selected:
        blocks.append(f"FILE: {ch.source_document} ({ch.page_or_row})\n{ch.text}")
    return "\n\n====================\n\n".join(blocks)


def _question_tokens(q: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", q.lower()))


def _is_near_duplicate(q: str, existing_tokens: List[Set[str]], threshold: float = 0.78) -> bool:
    toks = _question_tokens(q)
    if not toks:
        return True
    for prev in existing_tokens:
        union = toks | prev
        if union and (len(toks & prev) / len(union)) >= threshold:
            return True
    return False


def _normalize_filename(candidate: str, valid_files: Dict[str, str]) -> str:
    if not candidate:
        return ""
    base = Path(candidate.strip()).name.lower()
    if base in valid_files:
        return valid_files[base]
    for k, real in valid_files.items():
        if base in k or k in base:
            return real
    return ""


def _parse_and_validate_cases(
    raw_cases: list,
    valid_files: Dict[str, str],
    seen_tokens: List[Set[str]],
    start_idx: int = 1,
) -> List[EvalCase]:
    parsed: List[EvalCase] = []
    counter = start_idx

    for item in raw_cases:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        if len(question) < 10 or _is_near_duplicate(question, seen_tokens):
            continue

        raw_cat = str(item.get("category", "answerable")).strip().lower()
        if raw_cat not in {"answerable", "out_of_scope", "edge_case"}:
            raw_cat = "answerable"
        category = EvalCategory(raw_cat)

        should_refuse = bool(item.get("should_refuse", False))
        if category == EvalCategory.OUT_OF_SCOPE:
            should_refuse = True

        eg_raw = item.get("expected_grounding") or {}
        if not isinstance(eg_raw, dict):
            eg_raw = {}

        src_doc = _normalize_filename(str(eg_raw.get("source_document", "")), valid_files)
        exp_sources = [
            _normalize_filename(str(s), valid_files)
            for s in (eg_raw.get("expected_sources") or [])
        ]
        exp_sources = [s for s in dict.fromkeys(exp_sources) if s]
        if src_doc and src_doc not in exp_sources:
            exp_sources.insert(0, src_doc)
        if not src_doc and exp_sources:
            src_doc = exp_sources[0]

        key_facts = [
            str(f).strip()
            for f in (eg_raw.get("key_facts") or [])
            if str(f).strip()
        ]

        # Enforce grounding integrity for non-refusal cases
        if not should_refuse:
            if not src_doc or not key_facts:
                continue
        else:
            key_facts = []

        seen_tokens.append(_question_tokens(question))
        parsed.append(
            EvalCase(
                case_id=f"eval_{counter:02d}",
                category=category,
                question=question,
                expected_grounding=ExpectedGrounding(
                    source_document=src_doc,
                    expected_sources=exp_sources,
                    key_facts=key_facts,
                ),
                should_refuse=should_refuse,
                edge_type=str(item.get("edge_type")) if item.get("edge_type") else None,
                notes=str(item.get("notes", "")).strip(),
            )
        )
        counter += 1

    return parsed


def generate_eval_set(
    requirements: RequirementsDoc,
    docs_dir: Path,
    attached_tools: List[str],
    llm: LLMClientProtocol,
    *,
    min_cases: int = 20,
    target_cases: int = 24,
) -> List[EvalCase]:
    """Generate >= 20 diverse, document-grounded evaluation cases."""
    docs_path = Path(docs_dir)
    files = list_supported_files(docs_path)
    valid_files = {p.name.lower(): p.name for p in files}
    excerpts = _sample_diverse_excerpts(docs_path, max_excerpts=12)

    eval_prompt = load_prompt("eval_generator.txt")
    doc_list_str = ", ".join(sorted(valid_files.values()))

    # Generate in small category batches so small/rate-capped open models never truncate JSON.
    batch_specs = [
        ("answerable (part 1)", f"Generate EXACTLY 4 `answerable` cases spanning files in [{doc_list_str}]."),
        ("answerable (part 2)", f"Generate EXACTLY 4 MORE distinct `answerable` cases spanning files in [{doc_list_str}]."),
        ("answerable (part 3)", f"Generate EXACTLY 4 MORE distinct `answerable` cases spanning ALL files in [{doc_list_str}]."),
        ("out_of_scope (part 1)", "Generate EXACTLY 3 `out_of_scope` cases (should_refuse=true, key_facts=[])."),
        ("out_of_scope (part 2)", "Generate EXACTLY 3 MORE `out_of_scope` cases (should_refuse=true, key_facts=[])."),
        (
            "edge_case (part 1)",
            f"Generate EXACTLY 3 `edge_case` cases across [{doc_list_str}]: include `multi_doc` (2 docs in expected_sources) and `false_premise_trap`.",
        ),
        (
            "edge_case (part 2)",
            f"Generate EXACTLY 3 MORE `edge_case` cases across [{doc_list_str}]: include `numeric_boundary` and `ambiguous`.",
        ),
    ]

    seen_tokens: List[Set[str]] = []
    cases: List[EvalCase] = []

    for _label, instruction in batch_specs:
        existing_qs = "\n".join(f"- {c.question}" for c in cases)
        avoid_block = f"\nEXISTING QUESTIONS (do not repeat):\n{existing_qs}\n" if existing_qs else ""
        user_msg = (
            f"REQUIREMENTS:\n"
            f"Scope: {requirements.scope}\n"
            f"Audience: {requirements.audience}\n"
            f"Must Answer Topics: {json.dumps(requirements.must_answer_topics)}\n"
            f"Must Refuse Topics: {json.dumps(requirements.must_refuse_topics)}\n"
            f"Attached Tools: {json.dumps(attached_tools)}\n"
            f"Valid Filenames: [{doc_list_str}]\n\n"
            f"{instruction}\n"
            f"{avoid_block}\n"
            f"DOCUMENT EXCERPTS:\n{excerpts}"
        )
        payload = llm.chat_json(
            [
                {"role": "system", "content": eval_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=2600,
        )
        raw_list = payload.get("cases") if isinstance(payload, dict) else []
        batch_cases = _parse_and_validate_cases(
            raw_list or [], valid_files, seen_tokens, start_idx=len(cases) + 1
        )
        cases.extend(batch_cases)

    # Top-up loop if validation/dedup dropped count below min_cases
    attempts = 0
    while len(cases) < min_cases and attempts < 2:
        attempts += 1
        needed = (min_cases - len(cases)) + 3
        existing_qs = "\n".join(f"- {c.question}" for c in cases)
        cat_counts = {
            "answerable": sum(1 for c in cases if c.category == EvalCategory.ANSWERABLE),
            "out_of_scope": sum(1 for c in cases if c.category == EvalCategory.OUT_OF_SCOPE),
            "edge_case": sum(1 for c in cases if c.category == EvalCategory.EDGE_CASE),
        }
        topup_msg = (
            f"We currently have {len(cases)} valid cases ({cat_counts}). "
            f"Generate {needed} MORE distinct cases (avoiding duplicates of existing questions) "
            f"using Valid Filenames [{doc_list_str}].\n\n"
            f"EXISTING QUESTIONS (do not repeat):\n{existing_qs}\n\n"
            f"DOCUMENT EXCERPTS:\n{excerpts}"
        )
        extra_payload = llm.chat_json(
            [
                {"role": "system", "content": eval_prompt},
                {"role": "user", "content": topup_msg},
            ],
            temperature=0.4,
            max_tokens=2600,
        )
        extra_raw = extra_payload.get("cases") if isinstance(extra_payload, dict) else []
        more = _parse_and_validate_cases(
            extra_raw or [], valid_files, seen_tokens, start_idx=len(cases) + 1
        )
        cases.extend(more)

    if len(cases) < min_cases:
        raise RuntimeError(
            f"Eval generator produced only {len(cases)} valid cases after top-up (minimum {min_cases})."
        )
    return cases
