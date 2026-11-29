# ForgeAI Quality Report — `drydock_ptw_assistant`

## 1. Executive Summary
- **Brief:** I need a shipyard drydock Permit-to-Work (PTW) and confined-space safety officer assistant for yard supervisors and fire watchstanders. It should verify exact atmospheric gas limits, gas-test validity windows, fire-watch durations, LOTO padlock color codes, arc-flash PPE thresholds, and emergency muster/rescue limits from our three drydock safety PDFs, cite the exact manual, and strictly refuse medical diagnosis, live permit sign-offs, structural calculations, or crew payroll questions.
- **Model:** `gemini-3.5-flash-lite` | **Judge Model:** `gemini-3.1-flash-lite`
- **Intake Mode:** `unattended` | **Groundability Verdict:** `PASS`
- **Baseline Pass Rate (Iter 0):** 95.2% (20/21)
- **Final Pass Rate (Iter 0):** 95.2% (20/21) (+0.0%)
- **Final Grounding Rate:** 100.0% | **Refusal Accuracy:** 95.2%
- **Budget Used:** 63,216 / 500,000 tokens | 302.1s / 1200.0s

## 2. Groundability Guard
- Verdict: `PASS` — All core requirements and must‑answer topics are grounded in the provided PDFs. The brief’s request for atmospheric gas limits, gas‑test validity windows, fire‑watch durations, LOTO padlock color codes, and emergency muster/rescue limits is fully supported. Arc‑flash PPE thresholds are only partially covered in the available evidence, so that claim is marked partially supported. All must‑refuse topics are explicitly excluded in the manuals, enabling a refusal. No additional external data or tools are required.

## 3. Tool Selection Audit
| Tool | Attached | Guard Override | Reason |
|---|---|---|---|
| `csv_lookup` | NO | No | Rejected: document folder contains no CSV files. |
| `calculator` | NO | No | Not needed for this brief. |
| `weather_lookup` | NO | No | Not needed: no weather requirement in brief. |
| `current_date` | NO | No | Not needed for static policy/document lookups. |

## 4. Prompt Tournament Comparison
- **Winner:** `cand_evidence_quoted` — Selected cand_evidence_quoted (evidence_quoted) with pass_rate=66.7%, grounding=100.0%, refusal_acc=66.7%.

| Candidate | Strategy | Pass Rate | Correctness | Grounding | Refusal Acc | Avg Words | Selected |
|---|---|---|---|---|---|---|---|
| `cand_strict_concise` | `strict_concise` | 50.0% | 50.0% | 100.0% | 50.0% | 27 |  |
| `cand_evidence_quoted` | `evidence_quoted` | 66.7% | 66.7% | 100.0% | 66.7% | 29 | **WINNER** |
| `cand_structured_analyst` | `structured_analyst` | 50.0% | 50.0% | 83.3% | 50.0% | 24 |  |

## 5. Per-Iteration Scorecard
| Iter | Pass Rate | Answerable | Out-of-Scope | Edge Case | Grounding | Refusal Acc | Tokens | Failure Breakdown |
|---|---|---|---|---|---|---|---|---|
| 0 | 95.2% (20/21) | 100.0% | 100.0% | 80.0% | 100.0% | 95.2% | 29,968 | wrong_refusal:1 |

## 6. Critic–Optimizer Change Log
### Iteration 1 (95.2% -> 95.2%)
- *Stop note:* Target pass rate 90% reached.

## 7. What Still Fails and Why (Honest Failure Analysis)
1 of 21 cases still fail after optimization:

### `eval_16` — `wrong_refusal` (`edge_case`)
- **Question:** Is it safe to use a 10 kg ABC fire extinguisher during hot work if the work area is within 5 meters of the fire watch?
- **Scores:** grounded=True, correct=False, refusal_correct=False
- **Root Cause:** The assistant provided a canned refusal response despite the information being explicitly available in the provided context.
- **Agent Response Excerpt:** I’m sorry, but I can’t help with that.
