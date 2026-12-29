# FCFO-Bench-500 (v2)

Open synthetic benchmark for **2026 US self-employment tax, tax-adjusted cash runway, and non-US flat tax reserve** calculations (500 deterministic cases, MIT License). Built by [FreelanceCFO](https://freelancecfo.online) using the **2026 Schedule SE formula and SSA wage base ($184,500)**.

![FCFO-Bench-500 v2 Leaderboard](charts/leaderboard.png)

## Disclosure on v1 -> v2

Our first run (`v1`) capped `Qwen/Qwen2.5-7B-Instruct` at **190 new tokens** and `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` at **384 new tokens**. A full worked Schedule SE calculation takes ~260 tokens, so `v1` cut off answers mid-calculation and scored them as wrong. `v1` also overstated the FreelanceCFO row across all three categories even though production `src/lib/tax.ts` only implements self-employment tax (not the synthetic tax-adjusted runway formula).

**In `v2` (this release):**
- Every standard model runs with `max_new_tokens=2048` (`4096` for `gemini-2.5-flash`) and reasoning models with `max_new_tokens=8192`, all at `temperature=0.0`.
- Full raw model outputs, exact `output_tokens`, and a boolean `cut_off` flag are published in `results/raw/*.jsonl`.
- Cut-off answers are tracked in their own `Cut-Off` column and **never** counted as wrong. Any model run with `>5%` cut-off answers is excluded from summary rankings (raw JSONL still published).
- Every score in `results/leaderboard.json` and `charts/leaderboard.png` is rebuilt directly from `results/raw/*.jsonl` via one command: `python scripts/rebuild_all.py`.

---

## Results

### A. Given-Rules Arithmetic (`n = 90` stratified: `SE-001..030`, `RW-001..030`, `NU-001..030`)

Every prompt explicitly supplies the formula and 2026 constants (`92.35%` factor, `12.4%` Social Security up to `$184,500`, `2.9%` Medicare) and instructs: *"Show your steps, then end with: `FINAL: <number>`."* Tolerance: `+/-$1.00` for tax cases, `+/-0.5 days` for runway.

| Model | Compression / Limit | Exact (`n=90`) | Within 1% | US 2026 SE (`n=30`) | Runway (`n=30`) | Non-US (`n=30`) | Wrong | Cut-Off | Avg Tokens | SE Median / Max Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemini 2.5 Flash** (`gemini-2.5-flash`) | Hosted Free API (default thinking, `4096`) | **88/90 (97.8%)** | 90/90 (100.0%) | **28/30** (30/30 w/in 1%) | **30/30** | **30/30** | 2 | 0 | 297.8 | $0.07 / $1.53 |
| **Qwen 2.5 14B Instruct** (`Qwen/Qwen2.5-14B-Instruct`) | 4-bit NF4 (`2048`) | **57/90 (63.3%)** | 89/90 (98.9%) | **0/30** (30/30 w/in 1%) | **28/30** | **29/30** | 33 | 0 | 292.4 | $16.36 / $140.00 |
| **Qwen 2.5 Math 7B*** (`Qwen/Qwen2.5-Math-7B-Instruct`) | 4-bit NF4 (`2048`, `\boxed{}`) | **52/90 (57.8%)** | 75/90 (83.3%) | **0/30** (16/30 w/in 1%) | **23/30** | **29/30** | 38 | 0 | 357.4 | $177.46 / $161,460.22 |
| **Qwen 2.5 7B Instruct** (`Qwen/Qwen2.5-7B-Instruct`) | 4-bit NF4 (`2048`) | **52/90 (57.8%)** | 62/90 (68.9%) | **0/30** (3/30 w/in 1%) | **24/30** | **28/30** | 38 | 0 | 263.8 | $291.39 / $18,090.99 |
| **DeepSeek-R1-Distill 7B*** (`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`) | 4-bit NF4 (`8192`, `\boxed{}`) | **49/90 (54.4%)** | 53/90 (58.9%) | **0/30** (0/30 w/in 1%) | **21/30** | **28/30** | 41 | 0 | 370.9 | $5,545.63 / $24,949.31 |
| **Phi-4-mini Instruct** (`microsoft/Phi-4-mini-instruct`) | 4-bit NF4 (`2048`) | **33/90 (36.7%)** | 54/90 (60.0%) | **0/30** (0/30 w/in 1%) | **12/30** | **21/30** | 57 | 0 | 191.3 | $1,431.44 / $3,147.20 |
| **Mistral 7B v0.3** (`mistralai/Mistral-7B-Instruct-v0.3`) | 4-bit NF4 (`2048`) | **23/90 (25.6%)** | 41/90 (45.6%) | **0/30** (6/30 w/in 1%) | **3/30** | **20/30** | 67 | 0 | 263.4 | $367.13 / $156,519.18 |

#### Deterministic Code Verification (Separate 200-Case Production Check)

| Engine | Production Function & Script | US 2026 SE (`n=200`) | Runway (`n=150`) | Non-US (`n=150`) | Max Abs Error |
|---|---|---:|---:|---:|---:|
| **FreelanceCFO `src/lib/tax.ts`** | `computeSelfEmploymentTax(net, 'single', 2026)` (`scripts/eval_fcfo_prod.mjs`) | **200/200 (100.0%)** | N/A | N/A | **$0.00** |

> **Notes on Table A & Production Check:**
> - **FreelanceCFO row:** Kept separate from the 30-case LLM prompt tables so denominators never mix. Verified on all **200/200** `us_2026_se_tax` cases (`results/freelancecfo_prod_se_200_preds.jsonl`); runway and non-US flat tax are `N/A`.
> - **Gemini 2.5 Flash scope:** Gemini 2.5 Flash is a small, older hosted model and ran with default thinking (`temperature=0.0`, `maxOutputTokens=4096`, no `thinkingConfig` override; `output_tokens` sums `candidatesTokenCount + thoughtsTokenCount`).
> - **\*Extraction transparency:** `evaluate.py` extracts the number after `FINAL:` (post-`</think>`). `Qwen/Qwen2.5-Math-7B-Instruct` and `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` emitted LaTeX `\boxed{<number>}` on all 90 given-rules cases instead of `FINAL:`; rather than penalizing format style as `no_final`, `evaluate.py` parses `\boxed{<number>}` strictly as a fallback when `FINAL:` is absent and logs exact extraction counts in `results/leaderboard.json` (`extract_sources`). Any record with `cut_off: true` is always counted as `truncated`, never exact or wrong.
> - **What the raw answers show on Given-Rules:** When given the rules and room to finish, `gemini-2.5-flash` gets **88/90 exact (90/90 within 1%, max error $1.53)**, and `Qwen 2.5 14B` gets **89/90 within 1%** (30/30 SE cases within 1%, median error `$16.36`, missing the `$1.00` bar only from multi-digit decimal multiplication drift). Smaller 4-bit models show larger arithmetic and formula errors on multi-step SE tax (median errors `$177` to `$5,546`).

---

### B. Freelancer-Asked 2026 SE Tax (`n = 30`, `SE-001..030`, NO rules or `$184,500` cap given)

Same 30 net profits (`SE-001..030`), asked the way a real freelancer asks an LLM: *"I am a US sole proprietor freelancer with $X in 2026 Schedule C net business profit (single filer, no W-2 wages). What is my exact 2026 US self-employment tax (Schedule SE Social Security + regular Medicare, excluding Form 8959 Additional Medicare) in USD?"*

| Model | Exact (`n=30`) | Within 1% | Wrong | Cut-Off | Median / Max Err | Cited `$184,500` | Cited `$176,100` (2025) | Cited `$168,600` (2024) | Used `92.35%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemini 2.5 Flash** | **23/30 (76.7%)** | 27/30 | 7 | 0 | $0.15 / $1,041.72 | 1/30 | 26/30 | 6/30 | 30/30 |
| **Qwen 2.5 14B Instruct** | **0/30 (0.0%)** | 0/30 | 30 | 0 | $1,575.29 / $4,344.26 | 0/30 | 0/30 | 0/30 | 0/30 |
| **Qwen 2.5 7B Instruct** | **0/30 (0.0%)** | 1/30 | 30 | 0 | $1,373.51 / $4,338.93 | 0/30 | 0/30 | 0/30 | 0/30 |
| **Qwen 2.5 Math 7B** | **0/30 (0.0%)** | 0/30 | 30 | 0 | $9,043.42 / $15,334.51 | 0/30 | 0/30 | 0/30 | 0/30 |
| **Phi-4-mini Instruct** | **0/30 (0.0%)** | 6/30 | 30 | 0 | $1,393.99 / $4,999.62 | 0/30 | 0/30 | 0/30 | 8/30 |
| **Mistral 7B v0.3** | **0/30 (0.0%)** | 3/30 | 30 | 0 | $1,011.96 / $22,642.66 | 0/30 | 0/30 | 0/30 | 21/30 |
| *DeepSeek-R1-Distill 7B (excluded: `>5%` cut-off)* | *Excluded* | *N/A* | *27* | *2 (6.7%)* | *$1,424.96 / $17,750.54* | *0/30* | *0/30* | *0/30* | *0/30* |

> **What the raw answers show on Freelancer-Asked SE-30:**
> - **Old wage base on Gemini 2.5 Flash (hosted, default thinking):** it applied `92.35%` in all `30/30` answers and got `23/30` exact. Only 3 of the 30 profits are above the 2026 cap, and it missed all 3: two used the 2025 cap of `$176,100` and one used a projected `$179,300`, for errors up to **`$1,041.72`**. The other 4 misses were arithmetic slips of `$1.38` to `$15.30`. It named `$176,100` in 26 of 30 answers.
> - **Omitted `92.35%` factor on open weights:** `Qwen 2.5 14B` (which landed within 1% on `30/30` when given the rules) mentioned `92.35%` in `0/30` freelancer-asked outputs, applying `15.3%` directly to `100%` of net profit (`median error $1,575.29`, `max error $4,344.26`). `Qwen 2.5 7B` (`0/30`) and `Qwen 2.5 Math 7B` (`0/30`) showed the exact same omission.
> - **Cut-off rule:** `DeepSeek-R1-Distill-Qwen-7B` hit its `8,192`-token limit on `2/30` (`6.7%`) knowledge prompts (`SE-010`, `SE-026`) and is excluded from the Table B ranking per the `>5%` cut-off rule; its raw output remains published at `results/raw/deepseek_r1_7b_8192_knowledge_se30.jsonl`.

---

## Dataset & Formula Definitions (`dataset/fcfo_bench_500.jsonl`)

500 deterministic synthetic cases generated with `random.seed(2026)` in `generate_dataset.py`:
1. **`us_2026_se_tax` (200 cases, `SE-001..200`):** 2026 Schedule SE formula (`net_se = profit * 0.9235`, `12.4%` OASDI capped at the `$184,500` 2026 SSA wage base, plus `2.9%` Medicare uncapped). Excludes Form 8959 Additional Medicare Tax.
2. **`runway_days` (150 cases, `RW-001..150`):** Synthetic **Tax-Adjusted Net Runway Formula** (`round(((cash - tax_reserve) / monthly_expenses) * 30, 1)`). **Note:** This is a synthetic benchmark formula, distinct from FreelanceCFO's production `src/lib/runway.ts` (which does not subtract a tax reserve).
3. **`non_us_flat_tax` (150 cases, `NU-001..150`):** Monthly flat tax set-aside (`round((revenue - expenses) * (rate / 100), 2)`).

---

## Reproduce Everything in One Command

```bash
# 1. Verify dataset generation
python generate_dataset.py

# 2. Rebuild results/leaderboard.json and charts/leaderboard.png (1200x675) directly from results/raw/*.jsonl
python scripts/rebuild_all.py

# 3. Score any individual raw JSONL file
python evaluate.py --preds results/raw/qwen25_14b_cot_2048.jsonl
python evaluate.py --preds results/freelancecfo_prod_se_200_preds.jsonl
```

### Repository Layout
- `dataset/fcfo_bench_500.jsonl` - all 500 synthetic benchmark cases
- `evaluate.py` - deterministic scorer (`FINAL:` primary + `\boxed{}` fallback, separate `truncated` column)
- `scripts/rebuild_all.py` - one-command reproducible builder for `results/leaderboard.json` and `charts/leaderboard.png`
- `scripts/eval_fcfo_prod.mjs` - Node verification runner against FreelanceCFO production `computeSelfEmploymentTax`
- `results/raw/*.jsonl` - complete raw model outputs with `output_tokens` and `cut_off` flags for all 7 models (given-rules + freelancer-asked)
- `results/freelancecfo_prod_se_200_preds.jsonl` - FreelanceCFO production `computeSelfEmploymentTax` predictions (`200/200`)
- `results/leaderboard.json` - machine-readable benchmark summary
- `charts/leaderboard.png` - 1200x675 chart generated directly from `results/leaderboard.json`

## License

MIT License. Synthetic data only; zero real user records.
