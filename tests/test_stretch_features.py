"""Tests for stretch features: human checkpoint, regression mode, and factory vs baseline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from forgeai.config import ForgeConfig
from forgeai.llm import LLMResponse
from forgeai.pipeline.baseline import compare_factory_vs_baseline
from forgeai.pipeline.orchestrator import run_factory
from forgeai.pipeline.regression import run_regression_check
from forgeai.schemas import (
    AgentDefinition,
    BudgetStatus,
    EvalCase,
    EvalCategory,
    ExpectedGrounding,
    JudgeVerdict,
    OutputContract,
    RetrievalConfig,
)

ROOT = Path(__file__).resolve().parent.parent
DRYDOCK_DOCS = ROOT / "demos" / "drydock_safety" / "docs"
BASELINE_JSON = ROOT / "demos" / "drydock_safety" / "human_baseline_agent.json"


class _StretchFakeLLM:
    def __init__(self) -> None:
        self.tokens = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]
        self.tokens += 100
        ctx = user_msg.split("RETRIEVED_CONTEXT:")[-1].split("USER QUESTION:")[0]
        if "30 uninterrupted minutes" in ctx or "30 minutes" in ctx:
            if "helpful shipyard drydock safety assistant" in sys_msg.lower():
                # Human baseline forgets the 2x 9kg extinguisher detail on one case
                return LLMResponse(content="Fire watch is 30 uninterrupted minutes [source: policy.txt].", total_tokens=100)
            return LLMResponse(
                content="Fire watch is 30 uninterrupted minutes with two 9 kg ABC extinguishers [source: policy.txt].",
                total_tokens=100,
            )
        return LLMResponse(
            content="The updated manual does not specify 30 minutes [source: policy.txt].",
            total_tokens=100,
        )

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
            return {"questions": ["Target audience?"]}
        if "Requirements Architect" in sys_msg:
            return {
                "scope": "Drydock safety",
                "audience": "Supervisors",
                "tone": "Concise",
                "must_answer_topics": ["fire watch duration"],
                "must_refuse_topics": ["medical advice"],
            }
        if "Blinded QA Judge" in user_msg:
            ans = user_msg.split("CANDIDATE_RESPONSE:")[-1]
            has_30 = "30" in ans
            has_ext = "9 kg" in ans
            return {
                "refusal_detected": False,
                "refusal_correct": True,
                "fact_checklist": [
                    {"fact": "30 uninterrupted minutes", "covered": has_30, "evidence_quote": "30" if has_30 else ""},
                    {"fact": "two 9 kg ABC extinguishers", "covered": has_ext, "evidence_quote": "9 kg" if has_ext else ""},
                ],
                "unsupported_claims": [],
                "grounded": True,
                "correct": has_30 and has_ext,
                "reason": "Both facts covered." if (has_30 and has_ext) else "Missing 30 min or 9 kg extinguisher detail.",
            }
        return {}

    def budget_status(self) -> BudgetStatus:
        return BudgetStatus(max_tokens=100000, tokens_used=self.tokens, max_latency_sec=300, elapsed_sec=1.0)


class TestStretchFeatures(unittest.TestCase):
    def test_human_checkpoint_can_abort_before_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ckpt"
            llm = _StretchFakeLLM()
            cfg = ForgeConfig(api_key="mock")
            res = run_factory(
                brief="Drydock safety officer",
                docs_dir=DRYDOCK_DOCS,
                output_dir=out_dir,
                llm=llm,
                config=cfg,
                non_interactive=True,
                checkpoint_fn=lambda req, p: None,
            )
            self.assertTrue(res.halted)
            self.assertTrue((out_dir / "requirements.json").exists())
            self.assertFalse((out_dir / "agent_definition.json").exists())

    def test_regression_mode_detects_broken_case_when_docs_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            docs_v1 = tmp_path / "docs_v1"
            docs_v2 = tmp_path / "docs_v2"
            run_dir = tmp_path / "run_v1"
            docs_v1.mkdir()
            docs_v2.mkdir()
            run_dir.mkdir()

            (docs_v1 / "policy.txt").write_text(
                "Hot work fire watch lasts 30 uninterrupted minutes with two 9 kg ABC extinguishers.",
                encoding="utf-8",
            )
            # In v2, the policy doc accidentally dropped the 30-min rule
            (docs_v2 / "policy.txt").write_text(
                "Hot work requires wearing safety boots and gloves.",
                encoding="utf-8",
            )

            agent_def = AgentDefinition(
                name="ptw_test",
                brief="Safety",
                docs_dir=str(docs_v1),
                system_prompt="Answer from safety docs.",
                retrieval_config=RetrievalConfig(top_k=3, similarity_threshold=0.01),
                output_contract=OutputContract(),
            )
            (run_dir / "agent_definition.json").write_text(agent_def.model_dump_json(indent=2), encoding="utf-8")

            eval_cases = [
                EvalCase(
                    case_id="eval_01",
                    category=EvalCategory.ANSWERABLE,
                    question="How long is hot work fire watch and what extinguishers are needed?",
                    expected_grounding=ExpectedGrounding(
                        source_document="policy.txt",
                        expected_sources=["policy.txt"],
                        key_facts=["30 uninterrupted minutes", "two 9 kg ABC extinguishers"],
                    ),
                )
            ]
            (run_dir / "eval_set.json").write_text(
                json.dumps([c.model_dump(mode="json") for c in eval_cases], indent=2),
                encoding="utf-8",
            )

            # Pretend eval_01 passed on v1
            from forgeai.schemas import DeterministicChecks

            v1_verdict = JudgeVerdict(
                case_id="eval_01",
                category=EvalCategory.ANSWERABLE,
                passed=True,
                grounded=True,
                correct=True,
                refusal_correct=True,
                deterministic=DeterministicChecks(
                    refusal_detected=False, refusal_correct=True, fact_token_recall=1.0
                ),
            )
            (run_dir / "final_verdicts.json").write_text(
                json.dumps([v1_verdict.model_dump(mode="json")], indent=2),
                encoding="utf-8",
            )

            llm = _StretchFakeLLM()
            cfg = ForgeConfig(api_key="mock")
            reg = run_regression_check(run_dir, docs_v2, llm, cfg, output_dir=run_dir)
            self.assertEqual(reg["regressions_count"], 1)
            self.assertEqual(reg["new_pass_rate"], 0.0)
            self.assertTrue((run_dir / "regression_report.md").exists())

            # Also verify baseline comparison on v1 docs
            agent_def.docs_dir = str(docs_v1)
            (run_dir / "agent_definition.json").write_text(agent_def.model_dump_json(indent=2), encoding="utf-8")
            cmp_res = compare_factory_vs_baseline(run_dir, BASELINE_JSON, llm, cfg, output_dir=run_dir)
            self.assertEqual(cmp_res["factory_pass_rate"], 1.0)
            self.assertEqual(cmp_res["baseline_pass_rate"], 0.0)
            self.assertEqual(len(cmp_res["factory_wins"]), 1)
            self.assertTrue((run_dir / "baseline_comparison.md").exists())


if __name__ == "__main__":
    unittest.main()
