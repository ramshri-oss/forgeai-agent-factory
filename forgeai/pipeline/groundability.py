"""Stage 2: Groundability Guard - flags unsupported requirements before agent generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from forgeai.config import load_prompt
from forgeai.llm import LLMClientProtocol
from forgeai.retrieval.engine import HybridRetriever
from forgeai.schemas import (
    ClaimSupport,
    GroundabilityReport,
    GroundabilityVerdict,
    RequirementsDoc,
    RetrievalConfig,
)
from forgeai.tools.registry import describe_tools_for_prompt


def run_groundability_guard(
    requirements: RequirementsDoc,
    docs_dir: Path,
    llm: LLMClientProtocol,
    *,
    strict: bool = False,
    embedding_backend: str = "tfidf",
    embedding_model: str = "all-MiniLM-L6-v2",
) -> GroundabilityReport:
    """Verify whether documents + tools can actually support the brief & requirements."""
    retriever = HybridRetriever(
        Path(docs_dir),
        config=RetrievalConfig(chunk_size=700, chunk_overlap=100, top_k=4, similarity_threshold=0.04),
        embedding_backend=embedding_backend,
        embedding_model=embedding_model,
    )

    claims_to_check: List[str] = [requirements.brief] + list(requirements.must_answer_topics)
    # Deduplicate preserving order
    seen = set()
    unique_claims: List[str] = []
    for c in claims_to_check:
        norm = c.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            unique_claims.append(c.strip())

    evidence_blocks: List[str] = []
    lexical_scores: Dict[str, float] = {}

    for claim in unique_claims:
        cov = retriever.max_lexical_overlap(claim)
        lexical_scores[claim] = cov
        chunks = retriever.retrieve(claim, top_k=3)
        chunk_summary = "\n  ".join(
            f"[{ch.source_document} | {ch.page_or_row} | score={ch.score}] {ch.text[:750].replace(chr(10), ' ')}"
            for ch in chunks
        )
        evidence_blocks.append(
            f"CLAIM: {claim}\n  Deterministic lexical coverage: {cov}\n  Top retrieved evidence:\n  {chunk_summary or 'NO MATCHING CHUNKS'}"
        )

    inv_lines = [
        f"- {d.filename} ({d.file_type}, {d.num_pages_or_rows} pages/rows)"
        + (f" columns={d.columns}" if d.columns else "")
        for d in requirements.document_inventory.documents
    ]

    guard_prompt = load_prompt("groundability_guard.txt")
    payload = llm.chat_json(
        [
            {"role": "system", "content": guard_prompt},
            {
                "role": "user",
                "content": (
                    f"REQUIREMENTS:\n{json.dumps(requirements.model_dump(exclude={'document_inventory'}), indent=2)}\n\n"
                    f"DOCUMENT FILES:\n" + "\n".join(inv_lines) + "\n\n"
                    f"AVAILABLE TOOLS:\n{describe_tools_for_prompt()}\n\n"
                    f"EVIDENCE PROBE PER CLAIM:\n" + "\n\n".join(evidence_blocks)
                ),
            },
        ],
        temperature=0.0,
        max_tokens=2400,
    )

    raw_verdict = str(payload.get("verdict", "UNGROUNDABLE")).upper().strip()
    try:
        verdict = GroundabilityVerdict(raw_verdict)
    except ValueError:
        verdict = GroundabilityVerdict.UNGROUNDABLE

    raw_checks = payload.get("claim_checks") or []
    claim_checks: List[ClaimSupport] = []
    for item in raw_checks:
        if not isinstance(item, dict):
            continue
        claim_text = str(item.get("claim", "")).strip()
        status = str(item.get("status", "unsupported")).strip().lower()
        lex = lexical_scores.get(claim_text, retriever.max_lexical_overlap(claim_text))
        claim_checks.append(
            ClaimSupport(
                claim=claim_text,
                status=status,
                evidence_sources=[str(s) for s in (item.get("evidence_sources") or [])],
                lexical_coverage=lex,
                notes=str(item.get("notes", "")).strip(),
            )
        )

    # Deterministic floor: prevent optimistic small models from passing zero-evidence briefs
    if claim_checks:
        unsupported_count = sum(1 for c in claim_checks if c.status == "unsupported")
        zero_lex_count = sum(1 for c in claim_checks if c.lexical_coverage < 0.12)
        if unsupported_count > len(claim_checks) / 2 or (
            zero_lex_count == len(claim_checks) and len(claim_checks) > 0
        ):
            verdict = GroundabilityVerdict.UNGROUNDABLE
        elif unsupported_count > 0 and verdict == GroundabilityVerdict.PASS:
            verdict = GroundabilityVerdict.PARTIAL

    unsupported_requests = [
        str(x).strip()
        for x in (payload.get("unsupported_requests") or [])
        if str(x).strip()
    ]
    for chk in claim_checks:
        if chk.status == "unsupported" and chk.claim not in unsupported_requests:
            unsupported_requests.append(chk.claim)

    moved_to_refuse: List[str] = []
    halted = False
    if verdict == GroundabilityVerdict.UNGROUNDABLE:
        halted = True
    elif verdict == GroundabilityVerdict.PARTIAL:
        if strict:
            halted = True
        else:
            existing_refuse = {t.lower() for t in requirements.must_refuse_topics}
            for item in unsupported_requests:
                if item.lower() not in existing_refuse:
                    requirements.must_refuse_topics.append(f"Unsupported request (guarded): {item}")
                    moved_to_refuse.append(item)
                    existing_refuse.add(item.lower())

    return GroundabilityReport(
        verdict=verdict,
        summary=str(payload.get("summary", "")).strip(),
        claim_checks=claim_checks,
        unsupported_requests=unsupported_requests,
        moved_to_must_refuse=moved_to_refuse,
        halted=halted,
        recommendation=str(payload.get("recommendation", "")).strip(),
    )
