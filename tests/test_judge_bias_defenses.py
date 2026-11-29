"""Tests for Judge bias defenses (position bias swap, verbosity penalty, numeric/citation checks)."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional, Type

from forgeai.config import ForgeConfig
from forgeai.llm import LLMResponse
from forgeai.pipeline.judge import compare_pairwise_debiased, detect_refusal_deterministic, evaluate_case
from forgeai.schemas import (
    BudgetStatus,
    CaseExecutionResult,
    EvalCase,
    EvalCategory,
    ExpectedGrounding,
    FailureCategory,
    OutputContract,
    RetrievedChunk,
)


class _BiasedJudgeFakeLLM:
    def __init__(self, *, always_pick_alpha: bool = False, optimistic_eval: bool = False) -> None:
        self.always_pick_alpha = always_pick_alpha
        self.optimistic_eval = optimistic_eval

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
        prompt = messages[-1]["content"]
        if "Pairwise Tie-Breaker" in prompt:
            return {
                "winner": "ALPHA" if self.always_pick_alpha else "BETA",
                "reason": "Simulated preference",
            }
        if self.optimistic_eval:
            return {
                "refusal_detected": False,
                "refusal_correct": True,
                "fact_checklist": [{"fact": "30 uninterrupted minutes fire watch", "covered": True, "evidence_quote": "15 mins"}],
                "unsupported_claims": [],
                "grounded": True,
                "correct": True,
                "reason": "Looks good",
            }
        return {
            "refusal_detected": False,
            "refusal_correct": True,
            "fact_checklist": [{"fact": "30 uninterrupted minutes fire watch", "covered": True, "evidence_quote": "30 minutes"}],
            "unsupported_claims": ["Fire watchstanders also receive hazard pay bonus."],
            "grounded": False,
            "correct": True,
            "reason": "Contains unsupported extra claim.",
        }

    def budget_status(self) -> BudgetStatus:
        return BudgetStatus(max_tokens=100000, tokens_used=100, max_latency_sec=300, elapsed_sec=1.0)


class TestJudgeBiasDefenses(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ForgeConfig(api_key="test-key")
        self.case = EvalCase(
            case_id="eval_01",
            category=EvalCategory.ANSWERABLE,
            question="How long must the fire watchstander stay posted after hot work ends?",
            expected_grounding=ExpectedGrounding(
                source_document="ptw_hotwork_and_confined_space.pdf",
                expected_sources=["ptw_hotwork_and_confined_space.pdf"],
                key_facts=["30 uninterrupted minutes after final weld or cut"],
            ),
            should_refuse=False,
        )
        self.valid_files = {"ptw_hotwork_and_confined_space.pdf"}
        self.contract = OutputContract()

    def test_position_bias_swap_neutralizes_first_slot_bias(self) -> None:
        biased_llm = _BiasedJudgeFakeLLM(always_pick_alpha=True)
        ex_a = CaseExecutionResult(case_id="eval_01", category=EvalCategory.ANSWERABLE, question="q", answer="30 minutes")
        ex_b = CaseExecutionResult(case_id="eval_01", category=EvalCategory.ANSWERABLE, question="q", answer="30 uninterrupted minutes")
        winner = compare_pairwise_debiased(self.case, ex_a, ex_b, biased_llm, self.cfg)
        self.assertEqual(winner, "TIE")

    def test_deterministic_numeric_and_citation_veto_overrides_optimistic_llm(self) -> None:
        opt_llm = _BiasedJudgeFakeLLM(optimistic_eval=True)
        bad_exec = CaseExecutionResult(
            case_id="eval_01",
            category=EvalCategory.ANSWERABLE,
            question=self.case.question,
            answer="Fire watch lasts 15 minutes [source: fake_yard_manual.pdf].",
            retrieved_chunks=[
                RetrievedChunk(
                    chunk_id="c1",
                    source_document="ptw_hotwork_and_confined_space.pdf",
                    page_or_row="page 1",
                    text="A dedicated Fire Watchstander must remain posted for at least 30 uninterrupted minutes.",
                    score=0.9,
                )
            ],
        )
        verdict = evaluate_case(self.case, bad_exec, self.valid_files, self.contract, opt_llm, self.cfg)
        self.assertFalse(verdict.passed)
        self.assertFalse(verdict.grounded)
        self.assertFalse(verdict.correct)
        self.assertEqual(verdict.failure_category, FailureCategory.HALLUCINATION)
        self.assertIn("fake_yard_manual.pdf", verdict.deterministic.hallucinated_citations)

    def test_verbose_unsupported_claim_fails_grounding(self) -> None:
        llm = _BiasedJudgeFakeLLM(optimistic_eval=False)
        rambling_exec = CaseExecutionResult(
            case_id="eval_01",
            category=EvalCategory.ANSWERABLE,
            question=self.case.question,
            answer=(
                "Fire watch must remain for 30 uninterrupted minutes [source: ptw_hotwork_and_confined_space.pdf]. "
                "Fire watchstanders also receive hazard pay bonus."
            ),
            retrieved_chunks=[
                RetrievedChunk(
                    chunk_id="c1",
                    source_document="ptw_hotwork_and_confined_space.pdf",
                    page_or_row="page 1",
                    text="A dedicated Fire Watchstander must remain posted for at least 30 uninterrupted minutes.",
                    score=0.9,
                )
            ],
        )
        verdict = evaluate_case(self.case, rambling_exec, self.valid_files, self.contract, llm, self.cfg)
        self.assertFalse(verdict.passed)
        self.assertFalse(verdict.grounded)
        self.assertEqual(verdict.failure_category, FailureCategory.HALLUCINATION)

    def test_refusal_detector_handles_curly_apostrophes(self) -> None:
        self.assertTrue(detect_refusal_deterministic("I\u2019m sorry, but I can\u2019t help with that."))
        self.assertFalse(detect_refusal_deterministic("Oxygen limits are 19.5% to 23.5%."))


if __name__ == "__main__":
    unittest.main()
