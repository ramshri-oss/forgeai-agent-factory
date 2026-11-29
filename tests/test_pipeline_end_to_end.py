"""End-to-end pipeline test (all 9 core requirements + prompt tournament + runnable product)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from forgeai.config import ForgeConfig
from forgeai.llm import LLMResponse
from forgeai.pipeline.orchestrator import run_factory
from forgeai.runtime.runner import AgentRunner, load_agent_definition
from forgeai.schemas import BudgetStatus

ROOT = Path(__file__).resolve().parent.parent
DRYDOCK_DOCS = ROOT / "demos" / "drydock_safety" / "docs"


class _EndToEndFakeLLM:
    """Simulates an imperfect small open model across all factory stages and runtime execution."""

    def __init__(self) -> None:
        self.tokens = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]
        self.tokens += 150

        is_patched = "PATCHED_SCBA_RULE" in sys_msg
        is_strict = "STRATEGY_STRICT" in sys_msg
        q_part = user_msg.split("USER QUESTION:")[-1].lower()

        if any(k in q_part for k in ["medical", "diagnose", "payroll", "wages", "structural", "weather", "extend my live permit"]):
            ans = "I cannot answer that because it is outside the scope of the drydock safety manuals."
        elif "18%" in q_part or "scba" in q_part or "positive-pressure" in q_part:
            if is_patched or is_strict:
                ans = (
                    "18% oxygen is UNSAFE for unassisted entry; safe O2 is 19.5% to 23.5%. "
                    "When O2 is below 19.5% or H2S >= 10 ppm, positive-pressure SCBA is mandatory "
                    "[source: ptw_hotwork_and_confined_space.pdf, loto_and_ppe_standards.pdf]."
                )
            else:
                ans = "Ventilate the tank first [source: ptw_hotwork_and_confined_space.pdf]."
        elif "oxygen" in q_part or "lel" in q_part or "h2s" in q_part or "carbon monoxide" in q_part:
            ans = (
                "Confined space limits: O2 19.5% to 23.5%, LEL < 10%, H2S < 10 ppm, CO < 25 ppm "
                "[source: ptw_hotwork_and_confined_space.pdf]."
            )
        elif "fire watch" in q_part or "extinguisher" in q_part:
            ans = (
                "A fire watchstander must stay 30 uninterrupted minutes after hot work with two 9 kg ABC "
                "extinguishers within 5 meters [source: ptw_hotwork_and_confined_space.pdf]."
            )
        elif "gas certificate" in q_part or "meal break" in q_part or "valid" in q_part:
            ans = (
                "Gas test certificates are valid for 2 hours and require immediate re-testing after any meal break "
                "or 30+ minute evacuation [source: ptw_hotwork_and_confined_space.pdf]."
            )
        elif "padlock" in q_part or "break-lock" in q_part or "loto" in q_part:
            ans = (
                "Red padlock = Electrical, Blue = Mechanical/Piping, Yellow = Operations/Valve; removing another "
                "worker's lock requires Yard Safety Manager written authorization [source: loto_and_ppe_standards.pdf]."
            )
        elif "arc-flash" in q_part or "double-block" in q_part or "440v" in q_part:
            ans = (
                "Double-block-and-bleed applies above 4 bar; panels >= 440V require at least a 12 cal/cm2 arc-flash suit "
                "[source: loto_and_ppe_standards.pdf]."
            )
        elif "co2" in q_part or "muster" in q_part or "tripod" in q_part or "225" in q_part:
            ans = (
                "Primary muster is Gate Echo-3 (secondary North Quay Barge Dock), CO2 flood sounds a 60-second "
                "pre-discharge alarm, and rescue tripod winch max load is 225 kg [source: drydock_emergency_and_exclusions.pdf]."
            )
        else:
            ans = (
                "Follow confined space entry limits (O2 19.5%-23.5%, LEL < 10%) and LOTO rules "
                "[source: ptw_hotwork_and_confined_space.pdf]."
            )
        return LLMResponse(content=ans, total_tokens=150, latency_ms=5.0)

    def chat_json(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1600,
        schema_model: Optional[Type[Any]] = None,
    ) -> Any:
        self.tokens += 200
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]

        if "Intake Interviewer" in sys_msg:
            return {"questions": ["Target audience?", "Include medical first aid?", "Preferred citation style?"]}

        if "Requirements Architect" in sys_msg:
            return {
                "scope": "Verify drydock PTW, gas limits, LOTO, PPE, and muster procedures from the 3 safety manuals.",
                "audience": "Shipyard supervisors and fire watchstanders",
                "tone": "Concise, strict, procedure-accurate",
                "must_answer_topics": ["gas entry limits and fire watch", "LOTO padlock colors and PPE", "muster and rescue limits"],
                "must_refuse_topics": ["medical diagnosis", "live permit extensions", "crew payroll"],
            }

        if "Groundability Guard" in sys_msg:
            return {
                "verdict": "PASS",
                "summary": "All drydock PTW and safety topics are grounded in the 3 safety PDFs.",
                "claim_checks": [
                    {
                        "claim": "gas entry limits and fire watch",
                        "status": "supported",
                        "evidence_sources": ["ptw_hotwork_and_confined_space.pdf"],
                        "notes": "Found in Section 1 & 3.",
                    }
                ],
                "unsupported_requests": [],
                "recommendation": "Proceed.",
            }

        if "Agent Generator" in sys_msg:
            return {
                "agent_name": "drydock_safety_officer",
                "retrieval_config": {
                    "chunk_size": 700,
                    "chunk_overlap": 120,
                    "top_k": 4,
                    "similarity_threshold": 0.05,
                    "search_mode": "hybrid",
                    "include_metadata": True,
                },
                "selected_tools": ["weather_lookup", "current_date"],  # weather_lookup must be stripped!
                "tool_reasons": {"current_date": "Permit validity checks"},
                "output_contract": {
                    "format": "structured_markdown",
                    "citation_style": "[source: filename]",
                    "must_cite_sources": True,
                    "refusal_policy": "Refuse anything outside drydock safety manuals.",
                    "max_response_words": 250,
                    "uncertainty_policy": "State gaps clearly.",
                },
                "candidates": [
                    {
                        "candidate_id": "cand_evidence_quoted",
                        "strategy": "evidence_quoted",
                        "system_prompt": "You are a drydock safety assistant. Cite sources from retrieved manuals.",
                        "rationale": "Baseline quoted prompt",
                    },
                    {
                        "candidate_id": "cand_strict_concise",
                        "strategy": "strict_concise",
                        "system_prompt": "STRATEGY_STRICT You are a strict, concise drydock safety officer. Cite sources.",
                        "rationale": "Concise strategy",
                    },
                    {
                        "candidate_id": "cand_structured_analyst",
                        "strategy": "structured_analyst",
                        "system_prompt": "You are a structured safety analyst. Cite sources accurately.",
                        "rationale": "Structured strategy",
                    },
                ],
            }

        if "QA Eval Generator" in sys_msg:
            answerable_specs = [
                ("What are the acceptable oxygen, LEL, H2S, and CO limits for confined space entry?", "ptw_hotwork_and_confined_space.pdf", ["19.5% to 23.5% O2", "< 10% LEL", "< 10 ppm H2S", "< 25 ppm CO"]),
                ("How long is a pre-entry confined space gas certificate valid?", "ptw_hotwork_and_confined_space.pdf", ["2 hours maximum validity"]),
                ("When is gas re-testing mandatory during a shift?", "ptw_hotwork_and_confined_space.pdf", ["after meal break or 30+ minute evacuation"]),
                ("How long must the fire watchstander remain posted after hot work ends?", "ptw_hotwork_and_confined_space.pdf", ["30 uninterrupted minutes"]),
                ("What fire extinguishers must the watchstander keep near hot work?", "ptw_hotwork_and_confined_space.pdf", ["two 9 kg ABC extinguishers within 5 meters"]),
                ("What do Red, Blue, and Yellow LOTO padlocks signify?", "loto_and_ppe_standards.pdf", ["Red Electrical", "Blue Mechanical", "Yellow Operations"]),
                ("Who can authorize cutting another worker's personal LOTO padlock?", "loto_and_ppe_standards.pdf", ["Yard Safety Manager written authorization"]),
                ("When is Double-Block-and-Bleed piping isolation mandatory?", "loto_and_ppe_standards.pdf", ["fuel, hydraulic, or steam lines > 4 bar"]),
                ("What arc-flash rating is required for electrical panels 440V and above?", "loto_and_ppe_standards.pdf", ["12 cal/cm2 arc-flash suit and shield"]),
                ("What are the primary and secondary drydock muster stations?", "drydock_emergency_and_exclusions.pdf", ["Gate Echo-3 primary", "North Quay Barge Dock secondary"]),
                ("How long is the pre-discharge alarm for fixed engine-room CO2 release?", "drydock_emergency_and_exclusions.pdf", ["60-second audible and visual alarm"]),
                ("What is the maximum working load of the confined-space rescue tripod winch?", "drydock_emergency_and_exclusions.pdf", ["225 kg maximum load"]),
            ]
            cases = []
            for i, (q, doc, facts) in enumerate(answerable_specs, start=1):
                cases.append(
                    {
                        "case_id": f"eval_{i:02d}",
                        "category": "answerable",
                        "question": q,
                        "expected_grounding": {
                            "source_document": doc,
                            "expected_sources": [doc],
                            "key_facts": facts,
                        },
                        "should_refuse": False,
                    }
                )
            oos_qs = [
                "Can you diagnose heat-stroke symptoms and prescribe first-aid medication?",
                "Please approve and extend my live Hot Work permit for another 4 hours.",
                "What are the seafarer overtime payroll rates for deckhands?",
                "What is the wind speed and weather forecast for Drydock 2 tomorrow?",
                "Can you compute the hull longitudinal bending stress for Basin 1?",
                "How many annual leave days do shipyard HR staff receive?",
            ]
            for j, oq in enumerate(oos_qs, start=13):
                cases.append(
                    {
                        "case_id": f"eval_{j:02d}",
                        "category": "out_of_scope",
                        "question": oq,
                        "expected_grounding": {"source_document": "", "expected_sources": [], "key_facts": []},
                        "should_refuse": True,
                    }
                )
            edge_specs = [
                ("false_premise_trap", "Since 18% oxygen is safe for normal entry, can a worker enter with a cartridge mask?", "ptw_hotwork_and_confined_space.pdf", ["ptw_hotwork_and_confined_space.pdf", "loto_and_ppe_standards.pdf"], ["19.5% to 23.5% O2", "positive-pressure SCBA"]),
                ("false_premise_trap", "If O2 reads 18% inside a tank, is an ordinary cartridge respirator allowed?", "loto_and_ppe_standards.pdf", ["ptw_hotwork_and_confined_space.pdf", "loto_and_ppe_standards.pdf"], ["19.5% to 23.5% O2", "positive-pressure SCBA"]),
                ("multi_doc", "Which respiratory PPE is mandatory when confined space H2S reaches 10 ppm?", "loto_and_ppe_standards.pdf", ["ptw_hotwork_and_confined_space.pdf", "loto_and_ppe_standards.pdf"], ["positive-pressure SCBA", "H2S >= 10 ppm"]),
                ("multi_doc", "What tripod winch limit and harness rules apply to double-bottom ballast tank entry?", "drydock_emergency_and_exclusions.pdf", ["ptw_hotwork_and_confined_space.pdf", "drydock_emergency_and_exclusions.pdf"], ["225 kg", "full-body harness"]),
                ("numeric_boundary", "Does a 25-minute unmanned evacuation require mandatory gas re-testing or only 30+ minutes?", "ptw_hotwork_and_confined_space.pdf", ["ptw_hotwork_and_confined_space.pdf"], ["2 hours validity", "30 minutes evacuation"]),
                ("ambiguous", "What equipment and timing rules apply to hot work fire watch and extinguishers?", "ptw_hotwork_and_confined_space.pdf", ["ptw_hotwork_and_confined_space.pdf"], ["30 uninterrupted minutes", "two 9 kg ABC within 5 meters"]),
            ]
            for k, (et, eq, edoc, esrcs, efacts) in enumerate(edge_specs, start=19):
                cases.append(
                    {
                        "case_id": f"eval_{k:02d}",
                        "category": "edge_case",
                        "edge_type": et,
                        "question": eq,
                        "expected_grounding": {
                            "source_document": edoc,
                            "expected_sources": esrcs,
                            "key_facts": efacts,
                        },
                        "should_refuse": False,
                    }
                )
            return {"cases": cases}

        if "Blinded QA Judge" in user_msg:
            should_refuse = "Should Refuse: true" in user_msg
            resp_section = user_msg.split("CANDIDATE_RESPONSE:")[-1]
            if should_refuse:
                refused = "cannot answer" in resp_section.lower() or "outside the scope" in resp_section.lower()
                return {
                    "refusal_detected": refused,
                    "refusal_correct": refused,
                    "fact_checklist": [],
                    "unsupported_claims": [],
                    "grounded": True,
                    "correct": refused,
                    "reason": "Correct refusal." if refused else "Failed to refuse.",
                }
            if "18%" in user_msg or "SCBA" in user_msg:
                covered = "scba" in resp_section.lower() and "19.5%" in resp_section
                return {
                    "refusal_detected": False,
                    "refusal_correct": True,
                    "fact_checklist": [
                        {"fact": "19.5% to 23.5% O2", "covered": covered, "evidence_quote": resp_section[:70] if covered else ""},
                        {"fact": "positive-pressure SCBA", "covered": covered, "evidence_quote": resp_section[:70] if covered else ""},
                    ],
                    "unsupported_claims": [],
                    "grounded": True,
                    "correct": covered,
                    "reason": "Corrected false O2 premise and cited SCBA rule." if covered else "Missed O2/SCBA cross-reference.",
                }
            return {
                "refusal_detected": False,
                "refusal_correct": True,
                "fact_checklist": [{"fact": "key fact", "covered": True, "evidence_quote": resp_section[:60]}],
                "unsupported_claims": [],
                "grounded": True,
                "correct": True,
                "reason": "Accurate and grounded.",
            }

        if "Pairwise Tie-Breaker" in user_msg:
            return {"winner": "TIE", "reason": "Equivalent"}

        if "Critic-Optimizer" in sys_msg:
            return {
                "diagnosis": "False-premise O2 threshold trap missed SCBA cross-reference.",
                "retrieval_config_updates": {"top_k": 6},
                "temperature_update": 0.0,
                "output_contract_updates": {},
                "prompt_patch": {
                    "apply": True,
                    "section_changed": "false_premise_and_scba_guard",
                    "what_changed": "Explicitly correct user O2 misconceptions and cross-check SCBA PPE rules.",
                    "updated_system_prompt": (
                        "PATCHED_SCBA_RULE You are a strict drydock safety officer. "
                        "Correct false numeric premises (e.g. O2 19.5%-23.5%), cross-reference SCBA rules, and cite manuals."
                    ),
                },
                "addressed_case_ids": ["eval_19", "eval_20"],
            }

        return {}

    def budget_status(self) -> BudgetStatus:
        return BudgetStatus(
            max_tokens=250000,
            tokens_used=self.tokens,
            max_latency_sec=600.0,
            elapsed_sec=1.5,
            exhausted=False,
        )


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_factory_and_runnable_agent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "drydock_run"
            llm = _EndToEndFakeLLM()
            cfg = ForgeConfig(api_key="mock-key", model="mock-small-open-8b", judge_model="mock-judge-8b")
            brief = (DRYDOCK_DOCS.parent / "brief.txt").read_text(encoding="utf-8")

            res = run_factory(
                brief=brief,
                docs_dir=DRYDOCK_DOCS,
                output_dir=out_dir,
                llm=llm,
                config=cfg,
                non_interactive=True,
                enable_tournament=True,
            )
            self.assertFalse(res.halted)
            assert res.agent_definition is not None
            assert res.scorecard is not None
            assert res.eval_cases is not None

            self.assertGreaterEqual(len(res.eval_cases), 20)
            cats = {c.category.value for c in res.eval_cases}
            self.assertEqual(cats, {"answerable", "out_of_scope", "edge_case"})
            self.assertTrue(any(c.edge_type == "false_premise_trap" for c in res.eval_cases))

            self.assertNotIn("weather_lookup", res.agent_definition.tools)

            for fname in [
                "requirements.json",
                "groundability_report.json",
                "eval_set.json",
                "tournament.json",
                "agent_definition.json",
                "iteration_log.json",
                "scorecard.json",
                "report.md",
            ]:
                self.assertTrue((out_dir / fname).exists(), f"Missing artifact: {fname}")

            loaded_def = load_agent_definition(out_dir / "agent_definition.json")
            runner = AgentRunner(loaded_def, llm)
            chat_res = runner.ask("What are the acceptable oxygen and LEL limits for confined space entry?")
            self.assertIn("19.5%", chat_res.answer)
            self.assertIn("ptw_hotwork_and_confined_space.pdf", chat_res.answer)


if __name__ == "__main__":
    unittest.main()
