"""Regression mode: re-run an existing eval set when source documents change and report what broke."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from forgeai.config import ForgeConfig
from forgeai.ingestion.loader import inspect_documents
from forgeai.llm import LLMClientProtocol
from forgeai.pipeline.judge import evaluate_case
from forgeai.pipeline.optimizer import compute_iteration_metrics
from forgeai.runtime.runner import AgentRunner, load_agent_definition
from forgeai.schemas import EvalCase, IterationMetrics, JudgeVerdict


def run_regression_check(
    agent_dir: Path,
    new_docs_dir: Path,
    llm: LLMClientProtocol,
    config: ForgeConfig,
    *,
    output_dir: Optional[Path] = None,
) -> Dict:
    """Re-run saved eval_set.json against updated docs and classify regressions vs fixes."""
    agent_path = Path(agent_dir)
    agent_def = load_agent_definition(agent_path)
    eval_path = agent_path / "eval_set.json"
    if not eval_path.exists():
        raise FileNotFoundError(f"eval_set.json not found in {agent_path}")

    eval_cases = [
        EvalCase.model_validate(c)
        for c in json.loads(eval_path.read_text(encoding="utf-8"))
    ]

    old_verdicts_by_id: Dict[str, JudgeVerdict] = {}
    old_verdicts_path = agent_path / "final_verdicts.json"
    if old_verdicts_path.exists():
        for raw in json.loads(old_verdicts_path.read_text(encoding="utf-8")):
            v = JudgeVerdict.model_validate(raw)
            old_verdicts_by_id[v.case_id] = v

    docs_path = Path(new_docs_dir)
    inv = inspect_documents(docs_path)
    valid_files = {d.filename for d in inv.documents}

    runner = AgentRunner(
        agent_def,
        llm,
        docs_dir_override=docs_path,
        embedding_backend=config.embedding_backend,
        embedding_model=config.embedding_model,
    )
    rng = random.Random(config.seed)
    new_execs = []
    new_verdicts: List[JudgeVerdict] = []

    for case in eval_cases:
        ex = runner.ask(case.question, case_id=case.case_id, category=case.category)
        v = evaluate_case(case, ex, valid_files, agent_def.output_contract, llm, config, rng=rng)
        new_execs.append(ex)
        new_verdicts.append(v)

    new_metrics: IterationMetrics = compute_iteration_metrics(0, new_verdicts, new_execs, elapsed_sec=0.0)

    regressions: List[Dict] = []
    fixed: List[Dict] = []
    still_failing: List[Dict] = []

    cases_by_id = {c.case_id: c for c in eval_cases}
    for nv in new_verdicts:
        ov = old_verdicts_by_id.get(nv.case_id)
        case = cases_by_id[nv.case_id]
        entry = {
            "case_id": nv.case_id,
            "question": case.question,
            "old_passed": ov.passed if ov else None,
            "new_passed": nv.passed,
            "failure_category": nv.failure_category.value,
            "reason": nv.reason,
        }
        if ov is not None:
            if ov.passed and not nv.passed:
                regressions.append(entry)
            elif not ov.passed and nv.passed:
                fixed.append(entry)
            elif not nv.passed:
                still_failing.append(entry)
        elif not nv.passed:
            still_failing.append(entry)

    old_pass_rate = (
        round(sum(1 for v in old_verdicts_by_id.values() if v.passed) / max(1, len(old_verdicts_by_id)), 4)
        if old_verdicts_by_id
        else None
    )

    summary = {
        "agent_name": agent_def.name,
        "new_docs_dir": str(docs_path.resolve()),
        "old_pass_rate": old_pass_rate,
        "new_pass_rate": new_metrics.pass_rate,
        "regressions_count": len(regressions),
        "fixed_count": len(fixed),
        "still_failing_count": len(still_failing),
        "regressions": regressions,
        "fixed": fixed,
        "still_failing": still_failing,
        "metrics": new_metrics.model_dump(mode="json"),
    }

    report_lines = [
        f"# Regression Report — `{agent_def.name}`",
        "",
        f"- **Updated Docs:** `{docs_path}`",
        f"- **Previous Pass Rate:** {f'{old_pass_rate:.1%}' if old_pass_rate is not None else 'N/A'}",
        f"- **New Pass Rate:** {new_metrics.pass_rate:.1%} ({new_metrics.passed_cases}/{new_metrics.total_cases})",
        f"- **Regressions (PASS -> FAIL):** {len(regressions)}",
        f"- **Fixed (FAIL -> PASS):** {len(fixed)}",
        "",
        "## What Broke (Regressions)",
    ]
    if not regressions:
        report_lines.append("- None. No previously passing cases broke.")
    else:
        for r in regressions:
            report_lines.append(
                f"- **`{r['case_id']}`** (`{r['failure_category']}`): {r['question']}\n  - *Reason:* {r['reason']}"
            )

    report_lines.extend(["", "## Newly Passing / Fixed"])
    if not fixed:
        report_lines.append("- None.")
    else:
        for fx in fixed:
            report_lines.append(f"- **`{fx['case_id']}`**: {fx['question']}")

    report_md = "\n".join(report_lines).strip() + "\n"
    summary["report_markdown"] = report_md

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "regression_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out / "regression_report.md").write_text(report_md, encoding="utf-8")

    return summary
