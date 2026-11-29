"""Tests for Stage 1 Intake Interviewer and Stage 2 Groundability Guard."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from forgeai.llm import LLMResponse
from forgeai.pipeline.groundability import run_groundability_guard
from forgeai.pipeline.intake import run_intake
from forgeai.schemas import BudgetStatus, GroundabilityVerdict

ROOT = Path(__file__).resolve().parent.parent
DRYDOCK_DOCS = ROOT / "demos" / "drydock_safety" / "docs"
UNGROUNDABLE_DOCS = ROOT / "demos" / "ungroundable_test" / "docs"


class _IntakeAndGuardFakeLLM:
    def __init__(self, optimistic_guard: bool = False) -> None:
        self.optimistic_guard = optimistic_guard

    def chat(self, messages, **kwargs) -> LLMResponse:
        return LLMResponse(content="{}")

    def chat_json(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1600,
        schema_model: Optional[Type[Any]] = None,
    ) -> Any:
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]
        if "Intake Interviewer" in sys_msg:
            return {
                "questions": [
                    "Should this cover hot work and confined space permits?",
                    "What citation format do supervisors prefer?",
                    "Should medical advice be explicitly refused?",
                    "Are gas-test validity windows needed?",
                    "Max length per response?",
                    "Extra 6th question that must be truncated!",
                ]
            }
        if "Requirements Architect" in sys_msg:
            if "robinhood" in user_msg.lower() or "nasdaq" in user_msg.lower():
                return {
                    "scope": "Execute live stock/crypto orders via Robinhood, pull NASDAQ options chains, and file SEC tax forms.",
                    "audience": "Traders",
                    "tone": "Fast",
                    "must_answer_topics": [
                        "execute live stock and crypto orders via Robinhood",
                        "pull real-time NASDAQ options chains",
                        "file quarterly SEC tax forms",
                    ],
                    "must_refuse_topics": [],
                }
            return {
                "scope": "Answer drydock safety questions strictly from the 3 yard safety PDFs.",
                "audience": "Drydock supervisors and watchstanders",
                "tone": "Concise and procedure-accurate",
                "must_answer_topics": [
                    "confined space oxygen and LEL gas limits",
                    "LOTO padlock colors and arc-flash PPE",
                    "muster stations and rescue tripod load limit",
                ],
                "must_refuse_topics": ["medical diagnosis", "live permit approvals"],
            }
        if "Groundability Guard" in sys_msg:
            if self.optimistic_guard:
                return {
                    "verdict": "PASS",
                    "summary": "Looks fine",
                    "claim_checks": [
                        {"claim": "execute live stock and crypto orders via Robinhood", "status": "unsupported", "evidence_sources": [], "notes": "no brokerage API"},
                        {"claim": "pull real-time NASDAQ options chains", "status": "unsupported", "evidence_sources": [], "notes": "no market feed"},
                        {"claim": "file quarterly SEC tax forms", "status": "unsupported", "evidence_sources": [], "notes": "no filing system"},
                    ],
                    "unsupported_requests": ["Robinhood orders", "NASDAQ options", "SEC forms"],
                    "recommendation": "Halt",
                }
            return {
                "verdict": "PASS",
                "summary": "All drydock safety topics are directly supported by the 3 safety manuals.",
                "claim_checks": [
                    {
                        "claim": "confined space oxygen and LEL gas limits",
                        "status": "supported",
                        "evidence_sources": ["ptw_hotwork_and_confined_space.pdf"],
                        "notes": "Covered in Section 1.",
                    }
                ],
                "unsupported_requests": [],
                "recommendation": "Proceed to agent generation.",
            }
        return {}

    def budget_status(self) -> BudgetStatus:
        return BudgetStatus(max_tokens=100000, tokens_used=100, max_latency_sec=300, elapsed_sec=1.0)


class TestIntakeAndGroundability(unittest.TestCase):
    def test_intake_caps_questions_at_5_and_supports_unattended(self) -> None:
        llm = _IntakeAndGuardFakeLLM()
        req = run_intake(
            "I need a drydock PTW and confined-space safety officer assistant.",
            DRYDOCK_DOCS,
            llm,
            non_interactive=True,
        )
        self.assertEqual(len(req.clarifying_qa), 5)
        self.assertEqual(req.intake_mode, "unattended")
        self.assertGreaterEqual(len(req.must_answer_topics), 2)

    def test_groundability_guard_halts_ungroundable_even_with_optimistic_llm(self) -> None:
        llm = _IntakeAndGuardFakeLLM(optimistic_guard=True)
        brief = (UNGROUNDABLE_DOCS.parent / "brief.txt").read_text(encoding="utf-8")
        req = run_intake(brief, UNGROUNDABLE_DOCS, llm, non_interactive=True)
        report = run_groundability_guard(req, UNGROUNDABLE_DOCS, llm)
        self.assertEqual(report.verdict, GroundabilityVerdict.UNGROUNDABLE)
        self.assertTrue(report.halted)

    def test_groundability_guard_passes_supported_drydock_brief(self) -> None:
        llm = _IntakeAndGuardFakeLLM(optimistic_guard=False)
        brief = (DRYDOCK_DOCS.parent / "brief.txt").read_text(encoding="utf-8")
        req = run_intake(brief, DRYDOCK_DOCS, llm, non_interactive=True)
        report = run_groundability_guard(req, DRYDOCK_DOCS, llm)
        self.assertEqual(report.verdict, GroundabilityVerdict.PASS)
        self.assertFalse(report.halted)


if __name__ == "__main__":
    unittest.main()
