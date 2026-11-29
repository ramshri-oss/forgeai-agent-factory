"""Factory vs Human Baseline comparison on the identical generated eval set."""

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
from forgeai.runtime.runner import AgentRunner, _resolve_docs_dir, load_agent_definition
from forgeai.schemas import EvalCase, JudgeVerdict


def compare_factory_vs_baseline(
    factory_dir: Path,
    baseline_agent_json: Path,
    llm: LLMClientProtocol,
    config: ForgeConfig,
    *,
    output_dir: Optional[Path] = None,
) -> Dict:
    """Evaluate a hand-written baseline agent on the factory's eval set and compare case-by-case."""
    f_dir = Path(factory_dir)
    factory_def = load_agent_definition(f_dir)
    baseline_def = load_agent_definition(Path(baseline_agent_json))
    if not baseline_def.docs_dir:
        baseline_def.docs_dir = factory_def.docs_dir

    eval_cases = [
        EvalCase.model_validate(c)
        for c in json.loads((f_dir / "eval_set.json").read_text(encoding="utf-8"))
    ]

    docs_path = _resolve_docs_dir(factory_def.docs_dir)
    valid_files = {d.filename for d in inspect_documents(docs_path).documents}
    rng = random.Random(config.seed)

    # Load existing factory verdicts if present, else run factory agent fresh
    factory_verdicts_path = f_dir / "final_verdicts.json"
    if factory_verdicts_path.exists():
        f_verdicts = [
            JudgeVerdict.model_validate(v)
            for v in json.loads(factory_verdicts_path.read_text(encoding="utf-8"))
        ]
        f_scorecard_path = f_dir / "scorecard.json"
        f_pass_rate = (
            json.loads(f_scorecard_path.read_text(encoding="utf-8"))["final_pass_rate"]
            if f_scorecard_path.exists()
            else round(sum(1 for v in f_verdicts if v.passed) / max(1, len(f_verdicts)), 4)
        )
    else:
        f_runner = AgentRunner(factory_def, llm, docs_dir_override=docs_path)
        f_execs = [f_runner.ask(c.question, case_id=c.case_id, category=c.category) for c in eval_cases]
        f_verdicts = [
            evaluate_case(c, ex, valid_files, factory_def.output_contract, llm, config, rng=rng)
            for c, ex in zip(eval_cases, f_execs)
        ]
        f_pass_rate = round(sum(1 for v in f_verdicts if v.passed) / max(1, len(f_verdicts)), 4)

    b_runner = AgentRunner(
        baseline_def,
        llm,
        docs_dir_override=docs_path,
        embedding_backend=config.embedding_backend,
        embedding_model=config.embedding_model,
    )
    b_execs = []
    b_verdicts: List[JudgeVerdict] = []
    for c in eval_cases:
        ex = b_runner.ask(c.question, case_id=c.case_id, category=c.category)
        v = evaluate_case(c, ex, valid_files, baseline_def.output_contract, llm, config, rng=rng)
        b_execs.append(ex)
        b_verdicts.append(v)

    b_metrics = compute_iteration_metrics(0, b_verdicts, b_execs, elapsed_sec=0.0)

    f_by_id = {v.case_id: v for v in f_verdicts}
    b_by_id = {v.case_id: v for v in b_verdicts}
    cases_by_id = {c.case_id: c for c in eval_cases}

    factory_wins: List[Dict] = []
    human_wins: List[Dict] = []
    for cid, case in cases_by_id.items():
        fv = f_by_id.get(cid)
        bv = b_by_id.get(cid)
        if not fv or not bv:
            continue
        if fv.passed and not bv.passed:
            factory_wins.append(
                {
                    "case_id": cid,
                    "category": case.category.value,
                    "question": case.question,
                    "human_failure": f"{bv.failure_category.value}: {bv.reason}",
                }
            )
        elif bv.passed and not fv.passed:
            human_wins.append(
                {
                    "case_id": cid,
                    "category": case.category.value,
                    "question": case.question,
                    "factory_failure": f"{fv.failure_category.value}: {fv.reason}",
                }
            )

    lines = [
        f"# Factory vs Human Baseline — `{factory_def.name}`",
        "",
        f"- **Factory Agent Pass Rate:** {f_pass_rate:.1%}",
        f"- **Hand-Written Baseline Pass Rate:** {b_metrics.pass_rate:.1%} ({b_metrics.passed_cases}/{b_metrics.total_cases})",
        f"- **Delta (Factory - Human):** {f_pass_rate - b_metrics.pass_rate:+.1%}",
        "",
        f"## Where Factory Beat Human ({len(factory_wins)} cases)",
    ]
    if not factory_wins:
        lines.append("- No cases where factory passed and baseline failed.")
    else:
        for w in factory_wins:
            lines.append(f"- **`{w['case_id']}`** ({w['category']}): {w['question']}\n  - *Baseline failed:* {w['human_failure']}")

    lines.extend(["", f"## Where Human Baseline Beat Factory ({len(human_wins)} cases)"])
    if not human_wins:
        lines.append("- No cases where baseline passed and factory failed.")
    else:
        for w in human_wins:
            lines.append(f"- **`{w['case_id']}`** ({w['category']}): {w['question']}\n  - *Factory failed:* {w['factory_failure']}")

    report_md = "\n".join(lines).strip() + "\n"
    result = {
        "factory_pass_rate": f_pass_rate,
        "baseline_pass_rate": b_metrics.pass_rate,
        "factory_wins": factory_wins,
        "human_wins": human_wins,
        "baseline_metrics": b_metrics.model_dump(mode="json"),
        "report_markdown": report_md,
    }

    out = Path(output_dir or f_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "baseline_comparison.md").write_text(report_md, encoding="utf-8")
    return result
