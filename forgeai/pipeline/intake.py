"""Stage 1: Intake Interviewer - asks <=5 clarifying questions and builds RequirementsDoc."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, List, Optional

from forgeai.config import load_prompt
from forgeai.ingestion.loader import inspect_documents
from forgeai.llm import LLMClientProtocol
from forgeai.schemas import ClarifyingQA, DocumentInventory, RequirementsDoc


def _format_inventory_summary(inventory: DocumentInventory) -> str:
    lines = [f"Folder: {inventory.docs_dir} ({inventory.total_files} files)"]
    for doc in inventory.documents:
        cols = f" | Columns: {', '.join(doc.columns)}" if doc.columns else ""
        topics = f" | Topics: {', '.join(doc.extracted_topics[:8])}" if doc.extracted_topics else ""
        lines.append(
            f"- {doc.filename} ({doc.file_type}, {doc.num_pages_or_rows} pages/rows{cols}{topics})\n"
            f"  Preview: {doc.preview[:250].replace(chr(10), ' ')}"
        )
    return "\n".join(lines)


def run_intake(
    brief: str,
    docs_dir: Path,
    llm: LLMClientProtocol,
    *,
    non_interactive: bool = False,
    answer_fn: Optional[Callable[[str, int, int], str]] = None,
    predefined_answers: Optional[List[str]] = None,
) -> RequirementsDoc:
    """Inspect documents, ask up to 5 clarifying questions, and write RequirementsDoc."""
    inventory = inspect_documents(Path(docs_dir))
    if inventory.total_files == 0:
        raise ValueError(f"No supported documents found in {docs_dir}")

    inv_summary = _format_inventory_summary(inventory)
    q_prompt = load_prompt("intake_interviewer_questions.txt")

    q_payload = llm.chat_json(
        [
            {"role": "system", "content": q_prompt},
            {
                "role": "user",
                "content": (
                    f"BRIEF:\n{brief}\n\n"
                    f"DOCUMENT INVENTORY:\n{inv_summary}\n\n"
                    "Generate up to 5 clarifying questions."
                ),
            },
        ],
        temperature=0.2,
        max_tokens=2000,
    )
    raw_questions = q_payload.get("questions") if isinstance(q_payload, dict) else []
    questions = [str(q).strip() for q in (raw_questions or []) if str(q).strip()][:5]

    qa_pairs: List[ClarifyingQA] = []
    intake_mode = "unattended" if non_interactive else "interactive"

    for idx, question in enumerate(questions, start=1):
        if predefined_answers is not None and idx - 1 < len(predefined_answers):
            ans = predefined_answers[idx - 1].strip()
        elif non_interactive:
            ans = (
                "Unattended mode: rely strictly on the provided documents, keep answers concise "
                "with source citations, and refuse anything outside the documented scope."
            )
        elif answer_fn is not None:
            ans = answer_fn(question, idx, len(questions)).strip()
            if not ans:
                ans = "Use conservative, document-grounded default."
        else:
            ans = "Use conservative, document-grounded default."
        qa_pairs.append(ClarifyingQA(question=question, answer=ans))

    req_prompt = load_prompt("intake_interviewer_requirements.txt")
    qa_text = "\n".join(f"Q{i}: {qa.question}\nA{i}: {qa.answer}" for i, qa in enumerate(qa_pairs, 1))
    req_payload = llm.chat_json(
        [
            {"role": "system", "content": req_prompt},
            {
                "role": "user",
                "content": (
                    f"BRIEF:\n{brief}\n\n"
                    f"DOCUMENT INVENTORY:\n{inv_summary}\n\n"
                    f"CLARIFYING Q&A:\n{qa_text or 'None'}\n\n"
                    "Synthesize the structured requirements JSON."
                ),
            },
        ],
        temperature=0.1,
        max_tokens=2200,
    )

    if not isinstance(req_payload, dict):
        raise ValueError(f"Unexpected requirements payload: {json.dumps(req_payload)}")

    return RequirementsDoc(
        brief=brief.strip(),
        scope=str(req_payload.get("scope") or brief).strip(),
        audience=str(req_payload.get("audience") or "Internal staff").strip(),
        tone=str(req_payload.get("tone") or "Clear, concise, factual").strip(),
        must_answer_topics=[str(x).strip() for x in (req_payload.get("must_answer_topics") or []) if str(x).strip()],
        must_refuse_topics=[str(x).strip() for x in (req_payload.get("must_refuse_topics") or []) if str(x).strip()],
        clarifying_qa=qa_pairs,
        document_inventory=inventory,
        intake_mode=intake_mode,
    )
