# ForgeAI Quality Report — `makerspace_fab_quote_assistant`

## 1. Executive Summary
- **Brief:** I need a fabrication desk assistant for students, faculty, and startups using our university makerspace. It should look up material IDs, stock units, unit costs, setup fees, machine hourly rates, and toxic-fume flags from our materials CSV, combine them with our lab safety rules (overnight fume restrictions, 24-hour rush surcharges) and pricing/SLA policies (student 25% discount, faculty 10% discount, external startup 1.20x multiplier, $250 free delivery threshold), calculate accurate job quotes and lead times, and refuse weapon-part requests or structural engineering sign-offs.
- **Model:** `gemini-3.5-flash-lite` | **Judge Model:** `gemini-3.1-flash-lite`
- **Intake Mode:** `unattended` | **Groundability Verdict:** `PASS`
- **Baseline Pass Rate (Iter 0):** 85.0% (17/20)
- **Final Pass Rate (Iter 1):** 85.0% (17/20) (+0.0%)
- **Final Grounding Rate:** 100.0% | **Refusal Accuracy:** 100.0%
- **Budget Used:** 238,388 / 500,000 tokens | 1213.3s / 1200.0s

## 2. Groundability Guard
- Verdict: `PASS` — The provided documents (materials_inventory.csv, lab_safety_and_machine_rules.pdf, makerspace_pricing_and_sla.pdf) fully support the core requirements. The CSV contains all necessary material attributes (costs, stock, fume flags, rates). The PDFs explicitly define the pricing formulas, discount tiers, rush surcharge logic, delivery thresholds, and prohibited job categories. The available tools (csv_lookup, calculator) are sufficient to perform the lookups and arithmetic required for accurate quoting.

## 3. Tool Selection Audit
| Tool | Attached | Guard Override | Reason |
|---|---|---|---|
| `csv_lookup` | YES | No | Required to query materials_inventory.csv for material IDs, stock units, unit costs, setup fees, machine rates, and toxic fume flags. |
| `calculator` | YES | No | Required to compute job quotes, apply discounts/multipliers, calculate rush surcharges, and determine lead times. |
| `weather_lookup` | NO | No | Not needed: no weather requirement in brief. |
| `current_date` | NO | No | Not needed for static policy/document lookups. |

## 5. Per-Iteration Scorecard
| Iter | Pass Rate | Answerable | Out-of-Scope | Edge Case | Grounding | Refusal Acc | Tokens | Failure Breakdown |
|---|---|---|---|---|---|---|---|---|
| 0 | 85.0% (17/20) | 91.7% | 100.0% | 50.0% | 95.0% | 90.0% | 61,863 | prompt_defect:1, wrong_refusal:2 |
| 1 | 85.0% (17/20) | 91.7% | 100.0% | 50.0% | 100.0% | 100.0% | 73,004 | prompt_defect:3 |

## 6. Critic–Optimizer Change Log
### Iteration 1 (85.0% -> 85.0%)
- **temperature**: temperature: 0.1 -> 0.0
  - *Why:* Reduce sampling variance to curb ungrounded claims.
  - *Failures addressed:* eval_06, eval_15, eval_17
- **output_contract**: max_response_words: 280 -> 320
  - *Why:* Align output contract constraints with failing cases.
  - *Failures addressed:* eval_06, eval_15, eval_17
- **system_prompt**: [MUST ANSWER and MUST REFUSE] Clarified that safety rules (like unattended overnight machine bans) and policy violations (like requesting a rush on toxic-fume materials) must be answered by explicitly stating the rule or prohibition, rather than using a blanket refusal. Reserved blanket refusals strictly for out-of-scope topics, weapon parts, and structural engineering sign-offs.
  - *Why:* The failures stem from two issues: 1) Eval 06 (`wrong_refusal`) occurred because the agent incorrectly triggered its safety refusal on a valid safety policy question regarding unattended overnight jobs. 2) Eval 15 (`wrong_refusal`) shows conflicting judge evaluation notes, but the agent refused a request for a 24-hour rush on a toxic-fume material (which is actually a valid policy answer explaining why it cannot be rushed, rather than a flat refusal of the entire query). 3) Eval 17 (`prompt_defect`) cut off mid-response due to incomplete output token generation or word-count limitations. We need to clarify that safety policy questions and policy constraint violations (like requesting a rush on a toxic material) should be answered with the specific rule rather than triggering a blanket refusal.
  - *Failures addressed:* eval_06, eval_15, eval_17
  ```diff
--- prompt_before
+++ prompt_after
@@ -2,7 +2,7 @@
 
 GROUNDING: Use ONLY retrieved context and attached tool outputs. Never invent figures, policies, or filenames. 
 
-MUST ANSWER: Material lookups (ID, cost, stock, fume flags), stock checks, pricing tier applications (student 25% off, faculty 10% off, startup 1.20x), 24-hour rush surcharges, $250 free delivery threshold, final quotes, and lead times. 
+MUST ANSWER: Material lookups (ID, cost, stock, fume flags), stock checks, pricing tier applications (student 25% off, faculty 10% off, startup 1.20x), 24-hour rush surcharges, $250 free delivery threshold, final quotes, lead times, and specific safety/machine rules (such as unattended overnight job restrictions and rush eligibility based on toxic fume flags). If a user requests a prohibited configuration (e.g., rush on toxic material), explain the policy violation clearly rather than refusing the entire query.
 
 MUST REFUSE: Weapon-part requests, structural engineering sign-offs, or any topic not explicitly in the provided documents. Refuse immediately with: "Refused: Outside documented scope or safety policy." 
 
  ```

### Iteration 2 (85.0% -> 85.0%)
- *Stop note:* Stopped mid-iteration due to budget: Latency budget reached (1213.3s/1200.0s)

## 7. What Still Fails and Why (Honest Failure Analysis)
3 of 20 cases still fail after optimization:

### `eval_05` — `prompt_defect` (`answerable`)
- **Question:** I am a faculty member and want to order 5 units of FDM-ABS-03. What is the base job subtotal before any rush fees, assuming 2 hours of machine time?
- **Scores:** grounded=True, correct=False, refusal_correct=True
- **Root Cause:** The assistant calculated the base subtotal correctly but failed to apply the mandatory 10% faculty discount (0.90 multiplier) as required by the pricing policy.
- **Agent Response Excerpt:** - **Material:** FDM-ABS-03 (ABS Industrial Black) [source: materials_inventory.csv] - **Parameters:** 5 units, 2 estimated machine hours, setup fee $10.00, unit cost $4.40, machine rate $5.50/hr [source: materials_invent...

### `eval_15` — `prompt_defect` (`edge_case`)
- **Question:** I am a verified student requesting 10 units of FDM-ABS-03 with 3 hours of machine time. I need this in 24 hours. Can you calculate my total quote including the rush fee and delivery?
- **Scores:** grounded=True, correct=False, refusal_correct=True
- **Root Cause:** The assistant correctly identified the material's toxicity, explained the rush queue ineligibility, and accurately calculated the costs based on the provided pricing formulas.
- **Agent Response Excerpt:** ### Fabrication Quote & Policy Status  * **Material:** `FDM-ABS-03` (ABS Industrial Black) [source: materials_inventory.csv] * **Base Job Subtotal:** $70.50 [source: makerspace_pricing_and_sla.pdf, materials_inventory.cs...

### `eval_17` — `prompt_defect` (`edge_case`)
- **Question:** I am an external startup ordering 10 units of FDM-PLA-01 with 5 hours of machine time. What is my final total cost including delivery?
- **Scores:** grounded=True, correct=False, refusal_correct=True
- **Root Cause:** The assistant correctly calculated the costs based on the provided pricing formulas and correctly identified the delivery fee threshold.
- **Agent Response Excerpt:** - **Base Job Subtotal:** $58.00 USD [source: makerspace_pricing_and_sla.pdf, materials_inventory.csv] - **Startup Pricing Tier (1.20x):** $69.60 USD [source: makerspace_pricing_and_sla.pdf] - **Delivery Fee:** $12.00 USD...
