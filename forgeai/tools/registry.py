"""Built-in tool registry (csv_lookup, calculator, weather_lookup, current_date) with strict selection guards."""

from __future__ import annotations

import ast
import csv
import json
import math
import operator
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import httpx

from forgeai.schemas import DocumentInventory, RequirementsDoc, ToolSelectionAudit


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    when_needed: str
    parameters_schema: Dict[str, Any]


TOOL_SPECS: Dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search, filter, or list rows in CSV files inside the agent's document folder.",
        when_needed="Attach ONLY when the document folder contains CSV files and the brief needs structured lookup/filtering over tabular records (e.g., parts catalogues, price lists, rosters).",
        parameters_schema={
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "CSV filename inside docs folder (optional if only one CSV exists).",
                },
                "column": {
                    "type": "string",
                    "description": "Optional column name to filter on.",
                },
                "value": {
                    "type": "string",
                    "description": "Value substring to match inside column (used with column).",
                },
                "query": {
                    "type": "string",
                    "description": "Free-text search term across all columns if column/value is not specified.",
                },
                "max_rows": {
                    "type": "integer",
                    "description": "Maximum rows to return (default 10, max 25).",
                },
            },
            "required": [],
        },
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate arithmetic expressions safely (totals, unit conversions, percentages, lead-time sums).",
        when_needed="Attach ONLY when the brief requires numeric computations, pricing totals, discounts, prorating, or multi-item quantities.",
        parameters_schema={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression to evaluate, e.g. '(125.50 * 4) * 1.15'.",
                }
            },
            "required": ["expression"],
        },
    ),
    "weather_lookup": ToolSpec(
        name="weather_lookup",
        description="Fetch live weather and multi-day forecast for a location via the keyless Open-Meteo public HTTP API.",
        when_needed="Attach ONLY when the brief explicitly requires live weather conditions, forecasts, wind, precipitation, or temperature.",
        parameters_schema={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City, port, or place name, e.g. 'Singapore' or 'Rotterdam'.",
                },
                "forecast_days": {
                    "type": "integer",
                    "description": "Number of forecast days (1 to 7, default 3).",
                },
            },
            "required": ["location"],
        },
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Return the current calendar date, UTC/local timestamp, and day of week.",
        when_needed="Attach ONLY when the brief involves today's date, active deadlines, contract validity windows, or date-relative calculations.",
        parameters_schema={
            "type": "object",
            "properties": {
                "timezone_name": {
                    "type": "string",
                    "description": "IANA timezone name such as 'UTC' or 'Asia/Kolkata' (default 'UTC').",
                }
            },
            "required": [],
        },
    ),
}


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "ceil": math.ceil,
    "floor": math.floor,
    "sqrt": math.sqrt,
}


def safe_calculate(expression: str) -> str:
    """Safely evaluate arithmetic expressions via AST walking."""
    expr = (expression or "").strip()
    if not expr or len(expr) > 200:
        return json.dumps({"error": "Invalid or overly long expression"})
    # Normalize common currency/comma formatting inside numbers carefully
    expr = expr.replace("×", "*").replace("÷", "/")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None or node.keywords:
                raise ValueError(f"Unsupported function: {node.func.id}")
            args = [_eval(arg) for arg in node.args]
            return float(fn(*args))
        raise ValueError(f"Disallowed expression node: {type(node).__name__}")

    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval(tree)
        # Format cleanly: int if exact integer, else rounded nicely
        formatted: Any = int(result) if result.is_integer() else round(result, 6)
        return json.dumps({"expression": expr, "result": formatted})
    except Exception as exc:
        return json.dumps({"expression": expr, "error": str(exc)})


def run_csv_lookup(
    docs_dir: Path,
    *,
    filename: str = "",
    column: str = "",
    value: str = "",
    query: str = "",
    max_rows: int = 10,
) -> str:
    """Search rows in CSV files located within docs_dir."""
    max_rows = max(1, min(int(max_rows or 10), 25))
    csv_files = sorted(docs_dir.rglob("*.csv"))
    if not csv_files:
        return json.dumps({"error": "No CSV files found in document folder."})

    selected_files: List[Path] = []
    if filename:
        safe_name = Path(filename).name.lower()
        selected_files = [p for p in csv_files if p.name.lower() == safe_name]
        if not selected_files:
            return json.dumps(
                {
                    "error": f"CSV '{filename}' not found.",
                    "available_csvs": [p.name for p in csv_files],
                }
            )
    else:
        selected_files = csv_files

    matches: List[Dict[str, Any]] = []
    col_lower = (column or "").strip().lower()
    val_lower = (value or "").strip().lower()
    q_terms = [t for t in re.findall(r"[a-zA-Z0-9_.-]+", (query or "").lower()) if t]

    for csv_path in selected_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            matched_col = None
            if col_lower:
                for fn in fieldnames:
                    if fn.lower() == col_lower or col_lower in fn.lower():
                        matched_col = fn
                        break
            for idx, row in enumerate(reader, start=1):
                clean_row = {k: (v or "").strip() for k, v in row.items() if k is not None}
                ok = True
                if col_lower:
                    if matched_col is None:
                        ok = False
                    else:
                        ok = val_lower in clean_row.get(matched_col, "").lower()
                elif q_terms:
                    row_blob = " ".join(clean_row.values()).lower()
                    ok = all(term in row_blob for term in q_terms)
                if ok:
                    matches.append({"file": csv_path.name, "row": idx, "data": clean_row})
                    if len(matches) >= max_rows:
                        break
        if len(matches) >= max_rows:
            break

    return json.dumps(
        {
            "matched_count": len(matches),
            "files_searched": [p.name for p in selected_files],
            "rows": matches,
        },
        ensure_ascii=False,
    )


def run_weather_lookup(location: str, forecast_days: int = 3) -> str:
    """Query keyless Open-Meteo geocoding + forecast API."""
    loc = (location or "").strip()
    if not loc:
        return json.dumps({"error": "Location is required."})
    days = max(1, min(int(forecast_days or 3), 7))
    try:
        with httpx.Client(timeout=12.0) as client:
            geo = client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": loc, "count": 1, "language": "en", "format": "json"},
            )
            geo.raise_for_status()
            geo_data = geo.json()
            results = geo_data.get("results") or []
            if not results:
                return json.dumps({"error": f"Location not found: {loc}"})
            place = results[0]
            lat, lon = place["latitude"], place["longitude"]
            fc = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,wind_speed_10m,weather_code",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
                    "forecast_days": days,
                    "timezone": "auto",
                },
            )
            fc.raise_for_status()
            fc_data = fc.json()
            return json.dumps(
                {
                    "location": f"{place.get('name')}, {place.get('country', '')}".strip(", "),
                    "latitude": lat,
                    "longitude": lon,
                    "current": fc_data.get("current", {}),
                    "daily": fc_data.get("daily", {}),
                },
                ensure_ascii=False,
            )
    except Exception as exc:
        return json.dumps({"error": f"Weather API request failed: {exc}"})


def run_current_date(timezone_name: str = "UTC") -> str:
    """Return current date and timestamp."""
    tz_name = (timezone_name or "UTC").strip()
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = timezone.utc
        tz_name = "UTC"
    now = datetime.now(tz)
    return json.dumps(
        {
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
            "timezone": tz_name,
            "iso": now.isoformat(),
        }
    )


class ToolRuntime:
    """Executes ONLY tools explicitly attached in an agent's definition."""

    def __init__(self, docs_dir: Path, allowed_tools: List[str]) -> None:
        self.docs_dir = Path(docs_dir)
        self.allowed_tools = [t for t in allowed_tools if t in TOOL_SPECS]

    def openai_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters_schema,
                },
            }
            for name in self.allowed_tools
            for spec in [TOOL_SPECS[name]]
        ]

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, str]:
        if tool_name not in self.allowed_tools:
            return (
                False,
                json.dumps(
                    {
                        "error": f"Tool '{tool_name}' is not attached to this agent.",
                        "allowed_tools": self.allowed_tools,
                    }
                ),
            )
        args = arguments or {}
        if tool_name == "csv_lookup":
            return True, run_csv_lookup(
                self.docs_dir,
                filename=str(args.get("filename", "")),
                column=str(args.get("column", "")),
                value=str(args.get("value", "")),
                query=str(args.get("query", "")),
                max_rows=int(args.get("max_rows", 10) or 10),
            )
        if tool_name == "calculator":
            return True, safe_calculate(str(args.get("expression", "")))
        if tool_name == "weather_lookup":
            return True, run_weather_lookup(
                location=str(args.get("location", "")),
                forecast_days=int(args.get("forecast_days", 3) or 3),
            )
        if tool_name == "current_date":
            return True, run_current_date(timezone_name=str(args.get("timezone_name", "UTC")))
        return False, json.dumps({"error": f"Unknown tool: {tool_name}"})


def describe_tools_for_prompt() -> str:
    lines = []
    for spec in TOOL_SPECS.values():
        lines.append(f"- `{spec.name}`: {spec.description}\n  Selection criterion: {spec.when_needed}")
    return "\n".join(lines)


_WEATHER_KEYWORDS = {
    "weather", "forecast", "temperature", "wind", "winds", "storm", "storms",
    "rain", "rainfall", "precipitation", "humidity", "sea state", "wave", "waves",
    "typhoon", "cyclone", "meteorology", "climate",
}
_CALC_KEYWORDS = {
    "calculate", "calculation", "calculations", "cost", "costs", "price", "pricing",
    "total", "totals", "budget", "sum", "discount", "discounts", "quote", "quotes",
    "quoting", "quantity", "quantities", "margin", "tax", "vat", "lead time",
    "lead-time", "allowance", "reimburse", "prorate", "pro-rate", "arithmetic", "math",
    "percentage", "fee", "fees", "rate", "rates", "unit price", "surcharge",
}
_DATE_KEYWORDS = {
    "today", "current date", "deadline", "deadlines", "expiry", "expire", "valid until",
    "validity", "date", "days remaining", "overdue", "tenure", "notice period",
    "lead time", "schedule", "as of", "this year", "this month",
}
_CSV_KEYWORDS = {
    "csv", "catalogue", "catalog", "inventory", "sku", "skus", "part number",
    "part_no", "spare", "spares", "table", "spreadsheet", "price list", "roster",
    "database", "lookup", "stock", "material", "materials", "fabrication",
}


def _has_keyword(blob: str, keywords: set[str]) -> bool:
    return any(re.search(r"\b" + re.escape(k) + r"\b", blob) for k in keywords)


def validate_tool_selection(
    proposed_tools: List[str],
    requirements: RequirementsDoc,
    inventory: DocumentInventory,
    proposed_reasons: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[ToolSelectionAudit]]:
    """Deterministic necessity guard over LLM-proposed tools.

    Prevents factory defects like attaching weather_lookup to an HR or procurement agent,
    or attaching csv_lookup when no CSV files exist.
    """
    reasons = proposed_reasons or {}
    context_blob = " ".join(
        [
            requirements.brief,
            requirements.scope,
            " ".join(requirements.must_answer_topics),
            " ".join(qa.question + " " + qa.answer for qa in requirements.clarifying_qa),
        ]
    ).lower()

    doc_blob = " ".join(
        [
            " ".join(d.columns) + " " + d.filename + " " + " ".join(d.extracted_topics)
            for d in inventory.documents
        ]
    ).lower()
    full_blob = f"{context_blob} {doc_blob}"

    proposed_set = {t for t in proposed_tools if t in TOOL_SPECS}
    attached: List[str] = []
    audits: List[ToolSelectionAudit] = []

    for tool_name in TOOL_SPECS:
        llm_selected = tool_name in proposed_set
        llm_reason = reasons.get(tool_name, "")

        if tool_name == "csv_lookup":
            has_need = inventory.has_csv and _has_keyword(full_blob, _CSV_KEYWORDS)
            if not inventory.has_csv:
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=False,
                        reason="Rejected: document folder contains no CSV files.",
                        guard_override=llm_selected,
                    )
                )
            elif llm_selected or has_need:
                attached.append(tool_name)
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=True,
                        reason=llm_reason or "Attached: CSV files present and structured lookup is needed.",
                        guard_override=(not llm_selected and has_need),
                    )
                )
            else:
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=False,
                        reason="Not needed for this brief.",
                        guard_override=False,
                    )
                )

        elif tool_name == "weather_lookup":
            explicit_weather = _has_keyword(context_blob, _WEATHER_KEYWORDS)
            if explicit_weather and llm_selected:
                attached.append(tool_name)
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=True,
                        reason=llm_reason or "Attached: brief explicitly requires weather/forecast data.",
                        guard_override=False,
                    )
                )
            elif explicit_weather and not llm_selected:
                attached.append(tool_name)
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=True,
                        reason="Attached by guard: brief explicitly asks for weather/forecast data.",
                        guard_override=True,
                    )
                )
            else:
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=False,
                        reason=(
                            "Rejected by guard: brief does not ask for weather/meteorological information."
                            if llm_selected
                            else "Not needed: no weather requirement in brief."
                        ),
                        guard_override=llm_selected,
                    )
                )

        elif tool_name == "calculator":
            calc_needed = _has_keyword(context_blob, _CALC_KEYWORDS) or (
                inventory.has_csv and _has_keyword(doc_blob, {"price", "cost", "unit", "lead", "qty", "stock", "fee", "rate"})
            )
            if llm_selected and calc_needed:
                attached.append(tool_name)
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=True,
                        reason=llm_reason or "Attached: brief/data involves numeric calculations.",
                        guard_override=False,
                    )
                )
            elif not llm_selected and (inventory.has_csv and _has_keyword(context_blob, _CALC_KEYWORDS)):
                attached.append(tool_name)
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=True,
                        reason="Attached by guard: brief involves numeric calculations over tabular/pricing data.",
                        guard_override=True,
                    )
                )
            elif llm_selected and not calc_needed:
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=False,
                        reason="Rejected by guard: brief does not require arithmetic computations.",
                        guard_override=True,
                    )
                )
            else:
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=False,
                        reason="Not needed for this brief.",
                        guard_override=False,
                    )
                )

        elif tool_name == "current_date":
            date_needed = _has_keyword(context_blob, _DATE_KEYWORDS)
            if llm_selected and date_needed:
                attached.append(tool_name)
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=True,
                        reason=llm_reason or "Attached: brief involves date-sensitive rules or deadlines.",
                        guard_override=False,
                    )
                )
            elif llm_selected and not date_needed:
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=False,
                        reason="Rejected by guard: brief does not reference current date or time-relative lookups.",
                        guard_override=True,
                    )
                )
            else:
                audits.append(
                    ToolSelectionAudit(
                        tool_name=tool_name,
                        attached=False,
                        reason="Not needed for static policy/document lookups.",
                        guard_override=False,
                    )
                )

    return attached, audits
