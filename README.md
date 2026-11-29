# ForgeAI

A small-model-first agent factory: give it a one-paragraph brief and a folder of PDFs/CSVs, and it interviews you, refuses to build agents over unsupported claims, runs a prompt tournament, generates its own >= 20-case eval suite, patches its own prompt/retrieval bugs across up to 3 critic iterations, and hands back a runnable agent with an honest failure report.

```
brief + docs/
   │
   ├─► Intake Interviewer (<= 5 questions, CLI or --non-interactive)
   │        └─► requirements.json
   │
   ├─► Groundability Guard (lexical probe + LLM claim check -> HALT if unsupported)
   │        └─► groundability_report.json
   │
   ├─► Agent Generator + Tool Necessity Guard
   │        ├─► 3 distinct prompt candidates (strict / evidence-quoted / analyst)
   │        └─► strict tool allowlist (never attaches weather/CSV unless needed)
   │
   ├─► Eval Generator (>= 20 cases: answerable, out-of-scope, multi-doc, false-premise traps)
   │        └─► eval_set.json
   │
   ├─► Prompt Tournament (stratified slice + A/B & B/A swapped pairwise tie-breaker)
   │        └─► tournament.json
   │
   ├─► Critic-Optimizer Loop (<= 3 iters, unified prompt diffs, regression rollback, token budget)
   │        └─► agent_definition.json + iteration_log.json + scorecard.json + report.md
   │
   └─► Generic Chat Runner (`python -m forgeai chat --agent <dir> --trace`)
```

---

## Why I built it this way (and where small open models break)

Running every stage on an 8B-class open model fails in predictable places if you trust the model blindly:

1. **Models rubber-stamp impossible briefs.** Without a deterministic lexical coverage floor in `groundability.py`, a small model will happily say "PASS" to a brief asking for live brokerage trades over a library hours PDF. The guard checks token overlap per claim and forces `UNGROUNDABLE` if evidence isn't physically in the docs.
2. **Models attach shiny irrelevant tools.** Telling an LLM "pick tools from `[csv_lookup, calculator, weather_lookup, current_date]`" occasionally leaks `weather_lookup` into non-weather agents. `validate_tool_selection()` audits every tool against the brief + file extensions and strips unmotivated tools with a logged override reason.
3. **LLM-as-judge suffers from position bias, verbosity bias, and numeric blindness.**
   - *Numeric/citation override:* `judge.py` runs deterministic checks first — exact number matching (catching `15 minutes` vs `30 minutes`), filename regex validation (catching hallucinated `.pdf` citations), and word-count limits.
   - *Verbosity defense:* The judge scores an atomic `fact_checklist` plus an explicit `unsupported_claims` list instead of a 1–5 holistic score, so padding with extra guessed sentences fails grounding.
   - *Position-bias defense:* Retrieved chunks are shuffled before judging, and tournament tie-breaks run both `(A, B)` and `(B, A)` swapped passes, rejecting wins that flip when order flips.
4. **Full prompt rewrites during optimization cause regressions.** Instead of regenerating the prompt from scratch on iteration 1–3, `optimizer.py` classifies failures into `retrieval_miss`, `prompt_defect`, `hallucination`, or `wrong_refusal`, patches only the broken knob (e.g., `top_k`, `temperature`, or targeted prompt rule), records a `unified_diff`, and rolls back automatically if pass rate drops.
5. **Small models don't always emit native `tool_calls`.** `AgentRunner` supports both OpenAI `tool_calls` and a fallback `<tool_call>{...}</tool_call>` JSON parser so tool-using agents still work on minimal endpoints.

---

## Two Original Demo Domains (Avoids the PDF's Sample Briefs)

1. **`demos/drydock_safety/` — Shipyard Drydock PTW & Confined-Space Safety Officer**
   - 3 interconnected PDFs: `ptw_hotwork_and_confined_space.pdf`, `loto_and_ppe_standards.pdf`, `drydock_emergency_and_exclusions.pdf`.
   - Tests exact gas thresholds (19.5%–23.5% O2, <10% LEL, 30-min fire watch), padlock colors, false-premise traps, and strict refusal of medical/payroll/weather asks (`tools = []` or `current_date` only — zero `weather_lookup`, zero `csv_lookup`).
2. **`demos/makerspace_quoter/` — University Makerspace & CNC Fabrication Quoter**
   - `materials_inventory.csv` (18 materials) + `lab_safety_and_machine_rules.pdf` + `makerspace_pricing_and_sla.pdf`.
   - Tests CSV lookup + AST calculator math (student 25% discount, startup 1.20x, 35% rush fee, $250 delivery threshold) and overnight `toxic_fumes=Yes` safety blocks, while rejecting `weather_lookup`.
3. **`demos/ungroundable_test/` — Groundability Halt Test**
   - Brief asks for live Robinhood stock/crypto trades over `campus_library_hours.pdf` -> halts at Stage 2.

---

## Quickstart

```bash
cd forgeai
cp .env.example .env
# Add OPENAI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY or point OPENAI_BASE_URL to Ollama
```

Run the offline verification suite (16 unit + end-to-end tests, no API key needed):
```bash
python -m unittest discover -s tests -v
```

Inspect a document folder:
```bash
python -m forgeai inspect --docs demos/makerspace_quoter/docs
```

Run the factory unattended on either demo (or any unseen brief + folder):
```bash
python -m forgeai run --brief-file demos/drydock_safety/brief.txt --docs demos/drydock_safety/docs --out runs/drydock_safety --non-interactive
python -m forgeai run --brief-file demos/makerspace_quoter/brief.txt --docs demos/makerspace_quoter/docs --out runs/makerspace_quoter --non-interactive
```

Run interactively with a **Human Checkpoint** (edit/approve `requirements.json` before generation):
```bash
python -m forgeai run --brief-file demos/drydock_safety/brief.txt --docs demos/drydock_safety/docs --out runs/drydock_safety --checkpoint
```

Compare the factory-built agent against the hand-written baseline (`demos/drydock_safety/human_baseline_agent.json`):
```bash
python -m forgeai compare-baseline --factory runs/drydock_safety --baseline demos/drydock_safety/human_baseline_agent.json
```

Run **Regression Mode** after updating any document folder:
```bash
python -m forgeai regress --agent runs/drydock_safety --docs path/to/updated_docs --out runs/drydock_regress
```

Verify the groundability guard halts on an impossible brief:
```bash
python -m forgeai run --brief-file demos/ungroundable_test/brief.txt --docs demos/ungroundable_test/docs --out runs/ungroundable_test --non-interactive
```

Chat with any produced agent (add `--trace` or type `/trace` to inspect retrieved chunks and tool calls live):
```bash
python -m forgeai chat --agent runs/makerspace_quoter --trace
```

Launch the **Streamlit Web UI** (`app.py`, deployable to Streamlit Community Cloud or Hugging Face Spaces):
```bash
streamlit run app.py
```
