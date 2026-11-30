# doc-classifier: a cost-aware cascade for classifying 5M S3 documents under ₹1,00,000

**IDFY Assignment - Mahendra Yadav.** Submission: [`IDFY_Assignment_Mahendra_Yadav.pdf`](IDFY_Assignment_Mahendra_Yadav.pdf), 4 pages: **Part 1** pipeline design (flowchart, accept rule per stage, thresholds), **Part 2** working prototype (how to run, measured accuracy and cost, budget proof), **Part 3** the two-page approach doc ([`doc/approach.pdf`](doc/approach.pdf) on its own). Sources: `doc/design_prototype.html`, `doc/approach.html`, `doc/style.css`; rebuild with `cd doc && python build_pdf.py`.

This is the working prototype behind that doc. It builds a representative sample of the bucket as real files (11 formats, real OCR), runs the full cascade on it, and reports the accuracy it achieves and the cost per document it incurs, then checks both against the brief's bars.

**Headline (real LLM: Gemini 3.5 Flash-Lite, 3,600 unseen-layout test documents):** macro-F1 0.998, weakest critical-class recall 0.991 (strict, review counted as missed), 0.03% to human review, ₹0.00186/doc = **₹9,279 for 5M**. Harder split: F1 0.970, critical recall 0.952. All-in production plan with conservative assumptions: **₹56,688**, under a hard cap of ₹90,000 (₹1L minus a 10% reserve); worst-case unavoidable cost ₹54.1k, with the LLM rationed by the hard stop so spend cannot pass ₹90k. All six pass/fail bars pass. All ₹ figures use only the assignment's rates; from the LLM provider only token counts are used.

**Every number is generated, none is typed by hand:** see `results/tables.md` (scenarios, cost bridge, controller sweep), `results/errors.md` (confusion matrices and annotated failures) and the output of `src/verify.py`.

## Run

```bash
pip install -r requirements.txt          # plus the Tesseract binary (see requirements.txt)
python run_all.py --quick                # ~5 min: check everything runs
python run_all.py                        # full: ~7,900 docs; OCR dominates
python run_all.py --skip-data            # reuse data/ (the committed text snapshot): models, reports, checks only
python -m unittest discover -s tests     # unit tests
```

Or open `docclass_colab.ipynb` in Colab.

### Using a real LLM

The easiest setup is to copy `.env.example` to `.env` and fill in your key (`copy .env.example .env` on Windows). Every script loads it automatically, and `.env` is git-ignored. Variables set in the shell take precedence. Or set them directly. The LLM stage talks to any OpenAI-compatible endpoint:

```bash
export LLM_API_URL=https://api.openai.com/v1/chat/completions   # or Azure, vLLM, Ollama, ...
export LLM_API_KEY=...
export LLM_MODEL=gpt-4o-mini            # text model
export LLM_VISION_MODEL=gpt-4o-mini     # for scans with no readable text (default: LLM_MODEL)
export LLM_MAX_RS=500                   # hard cap on experiment spend, at the brief's rates
cd src && python smoke_llm.py           # 20-document smoke test (~₹0.5)
cd .. && python run_all.py --skip-data  # headline scenarios now use the real LLM
```

(PowerShell: `$env:LLM_API_URL = "..."` and so on.)

When an endpoint is set, the main, harder and adversarial scenarios run on the real LLM. The escalation ceiling is refitted with it, and token cost is metered from the API's reported usage. The simulator is still used for the "what if the LLM were worse" sweep and the stress tests. Every answer is cached in `cache/llm_cache.jsonl`, keyed by model, prompt version and content (never the document text itself), so re-runs are free. With `LLM_API_URL=replay` and `LLM_MODEL=gemini-3.5-flash-lite`, anyone can reproduce the recorded run exactly from that cache, without a key or any cost:

```bash
LLM_API_URL=replay LLM_MODEL=gemini-3.5-flash-lite python run_all.py --skip-data
```

## What `verify.py` checks

The bars were fixed before the real-LLM run, so they cannot be tuned to the result.

| | Bar | Source |
|---|---|---|
| R1 | macro-F1 ≥ 0.85, end-to-end | brief |
| R2 | recall ≥ 0.90 on every critical class, end-to-end | brief |
| R3 | projected cost for 5M ≤ ₹1,00,000 | brief |
| R4 | human-review share reported, and within the planned 3% capacity | brief ("say so and report how many") |
| R5 | 0 prompt-injection documents auto-labelled as the injected class | design doc claim |
| R6 | 0 over-budget runs across 160 controller stress runs | design doc claim |

It also reports strict lower bounds (every human-queued document counted as wrong), results on the harder split, and the LLM's accuracy on the documents actually escalated to it.

## Test sets

| Split | Documents | What it measures |
|---|---|---|
| `train` | 3,000 | 6 templates per class; thresholds fitted out-of-fold, holding out whole templates |
| `test` | 3,600 | 2 unseen templates per class, 4% exact duplicates, degraded scans |
| `test_hard` | 1,200 | the same unseen templates, plus rule-based paraphrasing, 30% missing titles, 35% cross-class text, 15% stapled second page from a confusable class, heavier blur |
| `adversarial` | 60 | text that tries to steer the LLM; half uses phrasings the regex guard knows and half is written to evade it |
| `realset/` | you add | public specimen documents, reported separately (`src/eval_real.py`, see `realset/README.md`) |

The paraphrasing is rule-based on purpose: if an LLM generated the text and an LLM also classified it, the score would be circular.

## Files (`src/`)

| File | Role |
|---|---|
| `classes.py` | The 15 classes, critical set, prevalence, confusable pairs, and the text synthesisers (normal, hard, adversarial) |
| `gen_data.py` | Writes the files in the manifest's format mix and `manifest.csv` (size, sha256) |
| `extract.py`, `extract_all.py` | Tier 1: text layer, or two-pass Tesseract OCR of page 1, with measured compute seconds |
| `pipeline.py` | Rules, fast and strong local models, per-class thresholds, critical-recall guard, escalation ceiling, injection guard, LLM fusion, budget controller with hard stop |
| `llm.py` | Prompt, `ApiLLM` (retries, cache, metered usage, vision, spend cap, replay), `SimulatedLLM` |
| `run.py` | Trains, streams every split, runs all scenarios and the controller sweep |
| `verify.py` | Pass/fail against the bars |
| `tables.py`, `errors.py`, `report.py`, `chart.py` | Generated tables, error analysis, bootstrap CIs, controller chart |
| `smoke_llm.py` | 20-document check of a real endpoint |
| `eval_real.py` | Real-document evaluation with Wilson intervals |

## Honest scope

* **Synthetic documents are cleaner than a real archive.** `test_hard` narrows that gap but doesn't close it. The `realset/` check gives direction only; certification is the pilot audit in the doc (§6).
* **Without an LLM key the LLM stage is simulated.** `verify.py` and `tables.md` say which mode produced the numbers.
* **Costs are measured** in vCPU-seconds on the machine that ran it and converted at the brief's rates. The doc's production budget deliberately assumes worse; `tables.md` has the line-by-line bridge.
* **What the budget guarantee does and doesn't cover.** The hard stop reserves money for the *forecast* cost of reading and extracting the remaining documents. A cost surprise larger than the reserve that arrives after LLM money is spent can still breach a deliberately tight stress budget. The full run passes all 160 stress runs because the LLM is a small share of spend. Quick mode (500 training documents, so far more escalation) breaches in the late-4×-OCR and price-shock runs. Under the real ₹1,00,000 budget, measured spend is about 10× below the ₹90k cap, so this is a stress-test limit, not a risk to the actual job. The fix, if wanted, is to pace LLM spend pro rata over the run and apply a pessimistic forecast to formats not yet seen.
* **The adaptive controller adds little over the hard stop on this data.** The escalation ceiling leaves it one precision step (0.95 → 0.93) to play with, so the hard stop is what keeps spend under budget. See the sweep table in `results/tables.md`.
* **Stage 3 (strong local model) settles very few documents** on clean text. It is kept as a hook for a layout model, and the pilot decides whether it earns its cost.

## Formats from the brief that the synthetic corpus lacks

`cd src && python format_check.py` converts real test documents to Outlook MSG, CSV and ZIP (holding PDFs and scans) and classifies them with the trained local tiers: 120 docs, 0 wrong labels (`results/format_check.md`). Per-resource measured / planned / worst-case spend is in `results/tables.md`.
