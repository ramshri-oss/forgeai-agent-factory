"""Tests for tool registry, safe execution, and strict tool-selection guards."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from forgeai.ingestion.loader import inspect_documents
from forgeai.schemas import ClarifyingQA, RequirementsDoc
from forgeai.tools.registry import (
    ToolRuntime,
    run_csv_lookup,
    run_current_date,
    safe_calculate,
    validate_tool_selection,
)

ROOT = Path(__file__).resolve().parent.parent
DRYDOCK_DOCS = ROOT / "demos" / "drydock_safety" / "docs"
MAKER_DOCS = ROOT / "demos" / "makerspace_quoter" / "docs"


class TestToolsAndGuards(unittest.TestCase):
    def test_safe_calculator(self) -> None:
        res = json.loads(safe_calculate("((16.50 * 4) + 35 + (28 * 2)) * 0.75"))
        self.assertAlmostEqual(res["result"], 117.75)

        unsafe = json.loads(safe_calculate("__import__('os').system('echo hi')"))
        self.assertIn("error", unsafe)

    def test_csv_lookup_and_date(self) -> None:
        out = json.loads(run_csv_lookup(MAKER_DOCS, column="material_id", value="CNC-ALU-31"))
        self.assertEqual(out["matched_count"], 1)
        self.assertEqual(out["rows"][0]["data"]["unit_cost_usd"], "16.50")

        date_out = json.loads(run_current_date("UTC"))
        self.assertRegex(date_out["date"], r"^\d{4}-\d{2}-\d{2}$")

    def test_runtime_blocks_unattached_tools(self) -> None:
        rt = ToolRuntime(DRYDOCK_DOCS, allowed_tools=[])
        allowed, out = rt.execute("weather_lookup", {"location": "Singapore"})
        self.assertFalse(allowed)
        self.assertIn("not attached", out)

    def test_tool_guard_rejects_weather_on_drydock_and_makerspace(self) -> None:
        dd_inv = inspect_documents(DRYDOCK_DOCS)
        dd_req = RequirementsDoc(
            brief="I need a drydock PTW and confined-space safety officer assistant.",
            scope="Drydock PTW, gas limits, LOTO, muster procedures",
            audience="Yard supervisors and fire watchstanders",
            tone="Concise",
            must_answer_topics=["confined space oxygen limits", "LOTO padlock colors"],
            must_refuse_topics=["medical diagnosis", "crew payroll"],
            clarifying_qa=[ClarifyingQA(question="Audience?", answer="Yard supervisors")],
            document_inventory=dd_inv,
        )
        attached, audits = validate_tool_selection(
            ["csv_lookup", "calculator", "weather_lookup", "current_date"],
            dd_req,
            dd_inv,
        )
        self.assertNotIn("weather_lookup", attached)
        self.assertNotIn("csv_lookup", attached)
        self.assertTrue(any(a.tool_name == "weather_lookup" and a.guard_override for a in audits))

        mk_inv = inspect_documents(MAKER_DOCS)
        mk_req = RequirementsDoc(
            brief="Makerspace fabrication desk assistant to look up materials CSV and calculate job quotes and lead times.",
            scope="3D printing, laser cutting, and CNC quoting",
            audience="Students, faculty, and startups",
            tone="Helpful and exact",
            must_answer_topics=["material pricing", "student discount", "24h rush surcharge"],
            must_refuse_topics=["weapon parts", "structural PE sign-off"],
            clarifying_qa=[],
            document_inventory=mk_inv,
        )
        attached_mk, _ = validate_tool_selection(
            ["csv_lookup", "calculator", "weather_lookup"], mk_req, mk_inv
        )
        self.assertIn("csv_lookup", attached_mk)
        self.assertIn("calculator", attached_mk)
        self.assertNotIn("weather_lookup", attached_mk)

    def test_tool_guard_allows_weather_when_explicitly_needed(self) -> None:
        dd_inv = inspect_documents(DRYDOCK_DOCS)
        wx_req = RequirementsDoc(
            brief="Provide daily port weather forecasts, wind speeds, and storm advisories for Rotterdam.",
            scope="Port weather forecasts",
            audience="Dispatchers",
            tone="Concise",
            must_answer_topics=["wind forecast", "temperature"],
            must_refuse_topics=[],
            clarifying_qa=[],
            document_inventory=dd_inv,
        )
        attached, _ = validate_tool_selection(["weather_lookup"], wx_req, dd_inv)
        self.assertIn("weather_lookup", attached)


if __name__ == "__main__":
    unittest.main()
