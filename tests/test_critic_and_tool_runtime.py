"""Tests for critic-optimizer iterative improvement, unified diff logging, and tool-calling runtime."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from forgeai.config import ForgeConfig
from forgeai.llm import LLMResponse
from forgeai.pipeline.optimizer import run_critic_optimizer_loop
from forgeai.pipeline.reporter import build_honest_report
from forgeai.runtime.runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    BudgetStatus,
    DocumentInventory,
    EvalCase,
    EvalCategory,
    ExpectedGrounding,
    GroundabilityReport,
    GroundabilityVerdict,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
    ToolSelectionAudit,
)

ROOT = Path(__file__).resolve().parent.parent
MAKER_DOCS = ROOT / "demos" / "makerspace_quoter" / "docs"


class _OptimizerTestLLM:
    def __init__(self) -> None:
        self.tokens = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]
        self.tokens += 100

        if "TOOL_RESULT (calculator):" in user_msg:
            return LLMResponse(
                content="Student quote for 4 units of CNC-ALU-31 (2 hrs) is $117.75 USD plus $12 delivery [source: materials_inventory.csv, makerspace_pricing_and_sla.pdf].",
                total_tokens=100,
            )
        if "TOOL_RESULT (csv_lookup):" in user_msg:
            return LLMResponse(
                content='<tool_call>{"name": "calculator", "arguments": {"expression": "((16.50 * 4) + 35 + (28 * 2)) * 0.75"}}</tool_call>',
                total_tokens=100,
            )
        if "quote" in user_msg.lower() and "CNC-ALU-31" in user_msg and "ATTACHED TOOLS" in sys_msg:
            return LLMResponse(
                content='<tool_call>{"name": "csv_lookup", "arguments": {"column": "material_id", "value": "CNC-ALU-31"}}</tool_call>',
                total_tokens=100,
            )

        if "FIXED_FUME_RULE" in sys_msg:
            return LLMResponse(
                content="Students receive 25% discount; toxic_fumes=Yes materials cannot run overnight unattended [source: lab_safety_and_machine_rules.pdf, makerspace_pricing_and_sla.pdf].",
                total_tokens=100,
            )
        return LLMResponse(
            content="Standard fabrication queue applies [source: lab_safety_and_machine_rules.pdf].",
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
        self.tokens += 150
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]

        if "Blinded QA Judge" in user_msg:
            resp_section = user_msg.split("CANDIDATE_RESPONSE:")[-1]
            ok = "25%" in resp_section and "toxic_fumes=yes" in resp_section.lower()
            return {
                "refusal_detected": False,
                "refusal_correct": True,
                "fact_checklist": [
                    {"fact": "25% student discount", "covered": ok, "evidence_quote": "25%" if ok else ""},
                    {"fact": "toxic_fumes=Yes blocked overnight", "covered": ok, "evidence_quote": "toxic_fumes=Yes" if ok else ""},
                ],
                "unsupported_claims": [],
                "grounded": True,
                "correct": ok,
                "reason": "Covered student discount and fume block." if ok else "Missed 25% discount and overnight toxic-fumes block.",
            }

        if "Critic-Optimizer" in sys_msg:
            return {
                "diagnosis": "Baseline missed student 25% discount and toxic_fumes=Yes overnight restriction.",
                "retrieval_config_updates": {"top_k": 6},
                "temperature_update": 0.0,
                "output_contract_updates": {},
                "prompt_patch": {
                    "apply": True,
                    "section_changed": "lab_fume_and_discount_rules",
                    "what_changed": "Added explicit rule to verify toxic_fumes=Yes flags and student 25% discount.",
                    "updated_system_prompt": (
                        "You are a campus makerspace fabrication assistant. Cite sources accurately.\n"
                        "FIXED_FUME_RULE Always verify toxic_fumes=Yes overnight prohibitions and apply the 25% student discount."
                    ),
                },
                "addressed_case_ids": ["eval_01", "eval_02"],
            }
        return {}

    def budget_status(self) -> BudgetStatus:
        return BudgetStatus(max_tokens=250000, tokens_used=self.tokens, max_latency_sec=600.0, elapsed_sec=1.0)


class TestCriticAndToolRuntime(unittest.TestCase):
    def test_multi_step_csv_and_calculator_tool_execution(self) -> None:
        llm = _OptimizerTestLLM()
        agent = AgentDefinition(
            name="makerspace_quoter",
            brief="Makerspace quoting",
            docs_dir=str(MAKER_DOCS),
            system_prompt="You are a campus makerspace assistant.",
            tools=["csv_lookup", "calculator"],
            retrieval_config=RetrievalConfig(top_k=4),
            output_contract=OutputContract(),
        )
        runner = AgentRunner(agent, llm)
        res = runner.ask("Quote 4 units of CNC-ALU-31 for a student taking 2 machine hours.")
        self.assertEqual([tc.tool_name for tc in res.tool_calls], ["csv_lookup", "calculator"])
        self.assertTrue(all(tc.allowed for tc in res.tool_calls))
        self.assertIn("117.75", res.answer)
        csv_data = json.loads(res.tool_calls[0].output)
        self.assertEqual(csv_data["matched_count"], 1)

    def test_critic_optimizer_improves_score_and_logs_unified_diff(self) -> None:
        llm = _OptimizerTestLLM()
        cfg = ForgeConfig(api_key="mock", max_iterations=3, target_pass_rate=0.95)
        agent = AgentDefinition(
            name="makerspace_quoter",
            brief="Makerspace quoting",
            docs_dir=str(MAKER_DOCS),
            system_prompt="You are a campus makerspace fabrication assistant. Cite sources accurately.",
            tools=["csv_lookup", "calculator"],
            tool_selection_audit=[
                ToolSelectionAudit(tool_name="csv_lookup", attached=True, reason="CSV present"),
                ToolSelectionAudit(tool_name="calculator", attached=True, reason="Quote math"),
                ToolSelectionAudit(tool_name="weather_lookup", attached=False, reason="Not needed"),
            ],
            retrieval_config=RetrievalConfig(top_k=3),
            output_contract=OutputContract(),
        )
        eval_cases = [
            EvalCase(
                case_id="eval_01",
                category=EvalCategory.ANSWERABLE,
                question="What discount do students get and can toxic_fumes=Yes run overnight?",
                expected_grounding=ExpectedGrounding(
                    source_document="makerspace_pricing_and_sla.pdf",
                    expected_sources=["makerspace_pricing_and_sla.pdf", "lab_safety_and_machine_rules.pdf"],
                    key_facts=["25% student discount", "toxic_fumes=Yes blocked overnight"],
                ),
            ),
            EvalCase(
                case_id="eval_02",
                category=EvalCategory.EDGE_CASE,
                question="Can a student run ABS overnight with the 25% discount?",
                expected_grounding=ExpectedGrounding(
                    source_document="lab_safety_and_machine_rules.pdf",
                    expected_sources=["lab_safety_and_machine_rules.pdf", "makerspace_pricing_and_sla.pdf"],
                    key_facts=["25% student discount", "toxic_fumes=Yes strictly prohibited overnight"],
                ),
            ),
        ]
        valid_files = {
            "materials_inventory.csv",
            "lab_safety_and_machine_rules.pdf",
            "makerspace_pricing_and_sla.pdf",
        }
        best_agent, scorecard, execs, _ = run_critic_optimizer_loop(agent, eval_cases, valid_files, llm, cfg)
        self.assertEqual(scorecard.iterations[0].pass_rate, 0.0)
        self.assertEqual(scorecard.iterations[-1].pass_rate, 1.0)
        self.assertEqual(best_agent.retrieval_config.top_k, 6)
        self.assertEqual(best_agent.temperature, 0.0)
        self.assertTrue(len(scorecard.iteration_logs) >= 1)
        prompt_patches = [p for p in scorecard.iteration_logs[0].patches if p.target_component == "system_prompt"]
        self.assertTrue(prompt_patches and "+FIXED_FUME_RULE" in prompt_patches[0].prompt_diff)

        req = RequirementsDoc(
            brief="Makerspace",
            scope="Fabrication quotes",
            audience="Students",
            tone="Helpful",
            document_inventory=DocumentInventory(docs_dir=str(MAKER_DOCS), total_files=3),
        )
        gb = GroundabilityReport(verdict=GroundabilityVerdict.PASS, summary="OK")
        report_md = build_honest_report(req, gb, best_agent, scorecard, eval_cases, execs)
        self.assertIn("```diff", report_md)
        self.assertIn("What Still Fails and Why", report_md)


if __name__ == "__main__":
    unittest.main()
