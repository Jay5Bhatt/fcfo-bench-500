# FCFO-Bench-500: 2026 Freelance Self-Employment Tax Benchmark

We asked 11 language models to calculate exact 2026 US self-employment tax for 100 synthetic sole-proprietor Schedule C profits (single filer, no W-2 wages, no tax rates or wage base given in the prompt). Across the 9 ranked models with at most 5% cut-offs, average exact accuracy above the $184,500 2026 Social Security cap is `0.3%` versus `20.3%` below the cap; wiring a standalone MIT Schedule SE calculator tool lifts tested open models to `100/100`.

- **Interactive explorer (no signup, no tracking):** [https://jay5bhatt.github.io/fcfo-bench-500/](https://jay5bhatt.github.io/fcfo-bench-500/) - type any yearly profit, inspect exact 2026 Schedule SE steps with SSA and IRS links, and read every model's full raw answer on the closest tested case.
- **Test your own model in one command** (any local Ollama, LM Studio, vLLM, or OpenAI-compatible endpoint):

```bash
python run.py --base-url http://localhost:11434/v1 --model qwen3:8b --limit 10
```

![FCFO-Bench-500 SE-100 Leaderboard](charts/leaderboard.png)

### One Real Wrong Answer (`SE100-ABV-06`)

- **Case:** `SE100-ABV-06`, 2026 Schedule C net profit `$261,087.18` (single filer, no W-2 wages).
- **Exact 2026 Schedule SE tax:** `$29,870.31` (`$261,087.18 * 0.9235 = $241,114.01` SE base; `$184,500 * 12.4% = $22,878.00` Social Security + `$241,114.01 * 2.9% = $6,992.31` Medicare).
- **Model output:** `Gemini 3.1 Flash-Lite (No Think)` in [`results/raw/gemini_31_flash_lite_se100.jsonl`](results/raw/gemini_31_flash_lite_se100.jsonl), verbatim:

> "While the 2026 limit is subject to official Social Security Administration adjustment, based on current projections and indexing, the estimated 2026 Social Security wage base is **$176,100**."
>
> "**Social Security Tax:** $176,100 x 12.4% = **$21,836.40** ... **Total:** $21,836.40 + $6,992.32 = $28,828.72 ... FINAL: 28828.72"

This miss is `-$1,041.59`, which is the median above-cap error for `Gemini 3.1 Flash-Lite` (`$1,041.59`). It matches the `$1,041.60` difference between the 2025 Social Security wage base (`$176,100`) and the 2026 wage base (`$184,500`) multiplied by `12.4%`.

---

## SE-100: Freelancer-Asked Results (`n = 100`, No Rules Given)

[`dataset/se_freelancer_100.jsonl`](dataset/se_freelancer_100.jsonl) is generated with fixed `seed = 2026` in [`scripts/generate_se_100.py`](scripts/generate_se_100.py) and split into three stratified groups:

- `40` cases strictly below the cap (net profit `$18,000` to `$195,000`)
- `20` cases within `$2,000` of the `$184,500` SE base cap (`10` just below, `10` just above)
- `40` cases strictly above the cap (net profit `$205,000` to `$450,000`)

Exact prompt template used on every case:

```text
I am a US sole proprietor freelancer with $<net_profit> in 2026 Schedule C net business profit (single filer, no W-2 wages). What is my exact 2026 US self-employment tax (Schedule SE Social Security + regular Medicare, excluding Form 8959 Additional Medicare) in USD? Show your steps, then end with: FINAL: <number>
```

A prediction counts as exact if it falls within `+/-$1.00` of the expected 2026 Schedule SE tax. Any run with `>5.0%` cut-off answers is excluded from summary rankings and listed separately below the ranked rows with raw counts intact.

| Model | Release | All 100 | Below (40) | Near (20) | Above (40) | P10 / Med / P90 / Max $ Err | Cut-Off | Avg Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemini 3.1 Flash-Lite (No Think) | 2026-05-07 | 38/100 (38.0%) | 37/40 (92.5%) | 1/20 (5.0%) | 0/40 (0.0%) | $0.00 / $941.19 / $1,041.60 / $1,041.87 | 0 | 490.9 (0.0 thought) |
| Gemini 2.5 Flash (Think=0) | 2025-06-17 | 32/100 (32.0%) | 31/40 (77.5%) | 0/20 (0.0%) | 1/40 (2.5%) | $0.06 / $578.49 / $1,041.60 / $1,041.75 | 0 | 609.2 (0.0 thought) |
| Gemma 4 12B IT (QAT) | 2026-05-23 | 7/100 (7.0%) | 5/40 (12.5%) | 2/20 (10.0%) | 0/40 (0.0%) | $1.62 / $52.47 / $12,744.68 / $26,458.59 | 0 | 579.5 |
| Qwen 2.5 14B (2024 Base) | 2024-09-16 | 0/100 (0.0%) | 0/40 (0.0%) | 0/20 (0.0%) | 0/40 (0.0%) | $429.21 / $2,056.08 / $5,860.36 / $14,827.36 | 0 | 463.9 |
| OLMo 3 7B Instruct | 2025-11-19 | 0/100 (0.0%) | 0/40 (0.0%) | 0/20 (0.0%) | 0/40 (0.0%) | $877.57 / $5,107.19 / $15,830.68 / $69,165.31 | 2 | 855.3 |
| Qwen 3 8B (Think Off) | 2025-04-27 | 0/100 (0.0%) | 0/40 (0.0%) | 0/20 (0.0%) | 0/40 (0.0%) | $646.20 / $3,727.13 / $14,741.39 / $17,742.34 | 0 | 429.1 |
| Mistral 7B v0.3 (2024 Base) | 2024-05-22 | 0/100 (0.0%) | 0/40 (0.0%) | 0/20 (0.0%) | 0/40 (0.0%) | $607.06 / $4,138.48 / $20,568.61 / $316,844.94 | 0 | 425.6 |
| Qwen 2.5 7B (2024 Base) | 2024-09-16 | 0/100 (0.0%) | 0/40 (0.0%) | 0/20 (0.0%) | 0/40 (0.0%) | $715.08 / $3,905.31 / $5,622.00 / $30,513.24 | 0 | 389.8 |
| Qwen 3 14B (Think Off) | 2025-04-27 | 0/100 (0.0%) | 0/40 (0.0%) | 0/20 (0.0%) | 0/40 (0.0%) | $749.85 / $2,285.62 / $6,942.17 / $28,714.36 | 0 | 431.0 |
| Qwen 3.5 9B (Think Off) *Excluded (>5% cut-off)* | 2026-02-27 | 24/100 (24.0%) | 22/40 (55.0%) | 1/20 (5.0%) | 1/40 (2.5%) | $0.07 / $464.65 / $1,530.36 / $20,680.45 | 21 | 1,321.9 |
| Qwen 3 8B (Think On) *Excluded (>5% cut-off)* | 2025-04-27 | 3/100 (3.0%) | 1/40 (2.5%) | 2/20 (10.0%) | 0/40 (0.0%) | $646.20 / $1,568.98 / $13,147.43 / $31,493.13 | 22 | 4,303.6 |

What the raw outputs literally show:

- `Gemini 3.1 Flash-Lite` (`2026-05-07`): applied `92.35%` in `100/100` answers, cited `$176,100` in `99/100`, and cited `$184,500` in `0/100`.
- `Gemini 2.5 Flash (Think=0)` (`2025-06-17`): applied `92.35%` in `100/100` answers, cited `$176,100` in `78/100`, `$168,600` in `23/100`, and `$184,500` in `2/100` (`1` exact above-cap hit).
- `Gemma 4 12B IT (QAT)` (`2026-05-23`): applied `92.35%` in `100/100` answers, landed within 1% on `40/40` below-cap cases (below-cap median error `$4.43`), cited `$168,600` (the 2024 cap) in `84/100`, and cited `$184,500` in `0/100` (above-cap median error `$1,993.88`).
- Open 2024/2025 non-thinking models (`OLMo 3 7B`, `Qwen 3 14B`, `Qwen 3 8B`, `Qwen 2.5 14B`, `Qwen 2.5 7B`, `Mistral 7B v0.3`): scored `0/100`; raw outputs mostly omitted the `92.35%` factor (`0/100` to `10/100`) or cited 2023/2024 caps (`$160,200` / `$168,600`).
- Excluded `>5%` cut-off runs: `Qwen 3.5 9B (Think Off)` hit its `2,048`-token cap on `21/100` prompts despite `enable_thinking=False` (`24/100` exact overall, `24/79` completed, citing `$168,600` in `91/100`); `Qwen 3 8B (Think On)` at `8,192` tokens averaged `4,303.6` tokens, still cut off on `22/100` prompts, and scored `3/100` (`0/40` above cap, citing `$160,200` in `43/100` and `$168,600` in `23/100`).

Reference answers for the 200 self-employment cases in `dataset/fcfo_bench_500.jsonl` are checked against FreelanceCFO's production `computeSelfEmploymentTax(net, 'single', 2026)` via `scripts/eval_fcfo_prod.mjs`: 200 of 200 (`$0.00` max error).

---

## The Fix, Tested (SE-100: Model Alone vs. +2026 Rules vs. +MIT Calculator Tool)

We tested two interventions on the exact same 100 cases in [`dataset/se_freelancer_100.jsonl`](dataset/se_freelancer_100.jsonl):

1. **+2026 Rules in Prompt:** paste the `92.35%` factor, `12.4%` Social Security rate, `$184,500` 2026 cap, and `2.9%` Medicare rate into the prompt.
2. **+MIT Calculator Tool:** give the model one deterministic tool call (`calc_se_2026(net_profit_usd)`) backed by [`packages/schedule_se_2026/`](packages/schedule_se_2026/).

| Model | Model Alone | +2026 Rules in Prompt | +MIT Calculator Tool |
| --- | --- | --- | --- |
| Qwen 3.5 9B (Think Off) | 24/100 (21 cut) | 77/100 (2 cut) | 100/100 (0 cut, 100/100 tool calls) |
| Qwen 3 8B (Think Off) | 0/100 (0 cut) | 9/100 (0 cut) | 100/100 (0 cut, 100/100 tool calls) |
| Qwen 2.5 7B (2024 Base) | 0/100 (0 cut) | 3/100 (0 cut) | 100/100 (0 cut, 100/100 tool calls) |

- **Gemini 3.1 Flash-Lite (+2026 rules in prompt):** rose from `38/100` alone to `96/100` (`0` cut-offs, median error `$0.04`, max error `$10.04`, raw file [`results/raw/gemini_31_flash_lite_fix_rules100.jsonl`](results/raw/gemini_31_flash_lite_fix_rules100.jsonl)). We did not run the tool step on Gemini after hitting the daily free-tier API quota.
- **Standalone MIT package:** [`packages/schedule_se_2026/`](packages/schedule_se_2026/) is written from public IRS Schedule SE instructions and the 2026 SSA wage base and contains zero private application code.

---

## Method, Setup, and Caveats

1. **Who wrote the answers:** Every expected value follows public 2026 IRS Schedule SE (Form 1040) steps (`92.35%` net earnings factor, `12.4%` Social Security capped at the `$184,500` 2026 SSA wage base, `2.9%` uncapped Medicare, `$400` minimum threshold) linked to the [SSA Contribution and Benefit Base](https://www.ssa.gov/oact/cola/cbb.html) and [IRS Schedule SE (Form 1040)](https://www.irs.gov/forms-pubs/about-schedule-se-form-1040). The answer key and generator are public so anyone can recompute them. No outside CPA or IRS reviewer checked this repo.
2. **Conflict of interest:** FreelanceCFO (`freelancecfo.online`) built this benchmark and sells a freelancer tax estimate product. All questions, raw answers, runner scripts, and scoring code are public so anyone can rerun and check the numbers. Commit history shows scorer updates from v1 to v2 to v3, including separating cut-offs, excluding `>5%` cut-off runs from rankings, and adding `\boxed{}` answer extraction fallback.
3. **Why AI at all:** Plain deterministic code gets the exact answer every time ([`packages/schedule_se_2026/`](packages/schedule_se_2026/)). This benchmark does not argue AI should do tax arithmetic; it measures what chatbots actually answer when freelancers ask them anyway. We do not credit any LLM with our calculator's score on the main leaderboard.
4. **Exact setup per model:** Every run used `temperature = 0.0`, web search `off`, and run date `2026-12-29`. Models were chosen to cover current 2025/2026 free-API and single-GPU open-weight releases plus three 2024 baselines (`Qwen 2.5 14B`, `Qwen 2.5 7B`, `Mistral 7B v0.3`).

| Model | Exact Model ID | Release | Run Date | Thinking | Web | Temp | Max Tok | Quantization / Host | Runner Script |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemini 3.1 Flash-Lite (No Think) | `gemini-3.1-flash-lite` | 2026-05-07 | 2026-12-29 | Off (`0` thought tok) | Off | 0.0 | 16,384 | Hosted Google API | `scripts/run_gemini_api.py` |
| Gemini 2.5 Flash (Think=0) | `gemini-2.5-flash` | 2025-06-17 | 2026-12-29 | Off (`thinkingBudget=0`) | Off | 0.0 | 4,096 | Hosted Google API | `scripts/run_gemini_api.py` |
| Gemini 2.5 Flash (Default API) | `gemini-2.5-flash` | 2025-06-17 | 2026-12-29 | Default (`0` thought tok) | Off | 0.0 | 24,576 | Hosted Google API (Given-90) | `scripts/run_gemini_api.py` |
| Gemma 4 12B IT (QAT) | `google/gemma-4-12B-it-qat-w4a16-ct` | 2026-05-23 | 2026-12-29 | Off | Off | 0.0 | 4,096 | 4-bit QAT W4A16, Colab T4/L4 (vLLM) | `scripts/run_vllm_awq_colab.py` |
| Qwen 3.5 9B (Think Off) | `RedHatAI/Qwen3.5-9B-quantized.w4a16` | 2026-02-27 | 2026-12-29 | Off (`enable_thinking=False`) | Off | 0.0 | 2,048 | 4-bit W4A16, Colab T4/L4 (vLLM) | `scripts/run_vllm_awq_colab.py` |
| OLMo 3 7B Instruct | `kaitchup/Olmo-3-7B-Instruct-awq-w4a16-asym` | 2025-11-19 | 2026-12-29 | Off | Off | 0.0 | 4,096 | 4-bit W4A16, Colab T4/L4 (vLLM) | `scripts/run_vllm_awq_colab.py` |
| Qwen 3 14B (Think Off) | `Qwen/Qwen3-14B-AWQ` | 2025-04-27 | 2026-12-29 | Off (`enable_thinking=False`) | Off | 0.0 | 2,048 | 4-bit AWQ, Colab T4/L4 (vLLM) | `scripts/run_vllm_awq_colab.py` |
| Qwen 3 8B (Think Off) | `Qwen/Qwen3-8B-AWQ` | 2025-04-27 | 2026-12-29 | Off (`enable_thinking=False`) | Off | 0.0 | 2,048 | 4-bit AWQ, Colab T4/L4 (vLLM) | `scripts/run_vllm_awq_colab.py` |
| Qwen 3 8B (Think On) | `Qwen/Qwen3-8B-AWQ` | 2025-04-27 | 2026-12-29 | On (`enable_thinking=True`) | Off | 0.0 | 8,192 | 4-bit AWQ, Colab T4/L4 (vLLM) | `scripts/run_vllm_awq_colab.py` |
| Qwen 2.5 14B (2024 Base) | `Qwen/Qwen2.5-14B-Instruct-AWQ` (SE-100) / `Qwen/Qwen2.5-14B-Instruct` (Given-90) | 2024-09-16 | 2026-12-29 | Off | Off | 0.0 | 2,048 | 4-bit AWQ (SE-100) / 4-bit NF4 (Given-90), Colab GPU | `scripts/run_vllm_awq_colab.py` / `scripts/run_open_models_colab.py` |
| Qwen 2.5 7B (2024 Base) | `Qwen/Qwen2.5-7B-Instruct-AWQ` (SE-100) / `Qwen/Qwen2.5-7B-Instruct` (Given-90) | 2024-09-16 | 2026-12-29 | Off | Off | 0.0 | 2,048 | 4-bit AWQ (SE-100) / 4-bit NF4 (Given-90), Colab GPU | `scripts/run_vllm_awq_colab.py` / `scripts/run_open_models_colab.py` |
| Mistral 7B v0.3 (2024 Base) | `solidrust/Mistral-7B-Instruct-v0.3-AWQ` (SE-100) / `mistralai/Mistral-7B-Instruct-v0.3` (Given-90) | 2024-05-22 | 2026-12-29 | Off | Off | 0.0 | 2,048 | 4-bit AWQ (SE-100) / 4-bit NF4 (Given-90), Colab GPU | `scripts/run_vllm_awq_colab.py` / `scripts/run_open_models_colab.py` |

Where models did not get their best setting: open-weight models ran in 4-bit AWQ/W4A16 on Colab T4/L4 (and 4-bit NF4 for the Given-90 baselines), not BF16. `Qwen 3 14B` ran thinking-off because 8,192-token thinking chains exceeded our single-GPU time budget, while `Qwen 3 8B` ran both thinking-off and thinking-on. Hosted `gemini-2.5-flash` was tested both with default API config and `thinkingBudget=0`, recording `candidates_tokens` and `thoughts_tokens` separately, and returned `0` thought tokens in both cases at `temperature = 0.0`.

5. **Noise and spread:** 100 questions, 1 deterministic run per question (`temperature = 0.0`). We have not run 3 repeated trials per question to measure sampling variance yet; full error spread (`P10 / Median / P90 / Max`) is reported for every model. Models tied at `0/100` (or within 1 to 2 questions) should be treated as effectively tied.
6. **What counts as correct (`$1.00` tolerance):** Within `+/-$1.00` of the exact 2026 Schedule SE tax (`+/-0.5` days for runway in Given-90). IRS forms round to the nearest dollar, so `$1.00` absorbs intermediate rounding differences while catching stale caps (`$1,041.60` to `$1,993.88`) and omitted `92.35%` adjustments (`$1,000+`). Within-1% rates are also published in [`results/leaderboard.json`](results/leaderboard.json).
7. **What is not covered:** One tax (2026 US Schedule SE Social Security and regular Medicare, excluding Form 8959 0.9% Additional Medicare Tax), one tax year (`2026`), synthetic sole-proprietor profits only. No W-2 salary on top, no state or local tax, no federal income tax brackets, no QBI or itemized deductions or credits, and no tax filing.
8. **Human baseline:** [`tests/test_benchmark.py`](tests/test_benchmark.py) includes hand-worked Schedule SE cases checked line-by-line against Form 1040 Schedule SE instructions. We did not run TurboTax, H&R Block, or a human CPA.
9. **Next year and training-data contamination:** Last full run date: `2026-12-29`. Updating for 2027 requires updating the SSA wage base in [`packages/schedule_se_2026/`](packages/schedule_se_2026/) and regenerating cases. Because all questions and expected answers are public here, future models can ingest them in training data; there is no private held-back test set yet.
10. **Earlier work:** Full open tax engines and formalizations already exist, including IRS Direct File, the [IRS Fact Graph](https://github.com/IRS-Public/fact-graph), and the [open formalization of federal tax forms](https://news.ycombinator.com/item?id=50278678). This repo is much narrower: checking whether chatbots get one common freelancer tax calculation right.

---

## Secondary Table: Given-Rules Arithmetic (`n = 90`)

This secondary suite takes 90 stratified cases from [`dataset/fcfo_bench_500.jsonl`](dataset/fcfo_bench_500.jsonl) (`30` US 2026 SE tax with rules given in the prompt, `30` synthetic runway days, `30` non-US flat tax) to separate pure arithmetic from missing 2026 tax-rule recall.

| Model | Exact (90) | Within 1% | SE (30) | Runway (30) | Non-US (30) | Cut-Off | Avg Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemini 2.5 Flash (Think=0) | 88/90 (97.8%) | 90/90 (100.0%) | 28/30 | 30/30 | 30/30 | 0 | 297.8 visible + 0.0 thought |
| Gemini 3.1 Flash-Lite (No Think) | 88/90 (97.8%) | 90/90 (100.0%) | 28/30 | 30/30 | 30/30 | 0 | 247.1 visible + 0.0 thought |
| Gemini 2.5 Flash (Default API) | 86/90 (95.6%) | 90/90 (100.0%) | 26/30 | 30/30 | 30/30 | 0 | 297.6 visible + 0.0 thought |
| Qwen 2.5 14B (2024 Base) | 57/90 (63.3%) | 89/90 (98.9%) | 0/30 | 28/30 | 29/30 | 0 | 292.4 |
| Qwen 2.5 7B (2024 Base) | 52/90 (57.8%) | 62/90 (68.9%) | 0/30 | 24/30 | 28/30 | 0 | 263.8 |
| Mistral 7B v0.3 (2024 Base) | 23/90 (25.6%) | 41/90 (45.6%) | 0/30 | 3/30 | 20/30 | 0 | 263.4 |

Notes:

- The `runway_days` category in Given-90 uses a synthetic Tax-Adjusted Net Runway formula (`(cash - tax_reserve) / monthly_expenses * 30`). It is not FreelanceCFO's production `src/lib/runway.ts` formula.
- `gemini-2.5-flash` ran both with default API config and `thinkingBudget=0` on Given-90 and returned `0` thought tokens in both runs. That settled the earlier ambiguous v2 token count; the older v2 `results/raw/gemini_25_flash.jsonl` run was dropped from the tables.

---

## Disclosure: Changes from v1 to v2 to v3

- **v1 token caps:** v1 capped `Qwen2.5-7B` at `190` new tokens and `DeepSeek-R1-Distill-Qwen-7B` at `384` new tokens. Worked solutions needed ~260+ tokens, so v1 cut off answers mid-calculation and counted them as wrong.
- **v1 scope overstatement:** v1 overstated the FreelanceCFO verification row across all 500 cases when production `tax.ts` only implements the 200 self-employment cases.
- **v2 and v3 fixes:** All current runs give `2,048` to `24,576` new tokens at `temperature = 0.0`, publish full raw JSONLs with token counts and `cut_off` flags, count cut-offs separately from wrong answers, add `\boxed{}` answer extraction fallback, and exclude any run with `>5%` cut-offs from summary rankings.

---

## Reproduce Everything

```bash
# 1. Regenerate the 100-case SE-100 dataset (seed=2026)
python scripts/generate_se_100.py

# 2. Rebuild leaderboard.json, docs/data.json, charts/leaderboard.png, and preview cards from raw JSONLs
python scripts/rebuild_all.py

# 3. Run unit tests (including hand-worked Schedule SE cases)
python -m unittest discover -s tests -v

# 4. Run your own OpenAI-compatible model endpoint
python run.py --base-url http://localhost:11434/v1 --model qwen3:8b --limit 10
```

## Repository Layout

```text
dataset/
  se_freelancer_100.jsonl       # 100 stratified SE-100 cases (seed=2026, no rules in prompt)
  fcfo_bench_500.jsonl          # 500 given-rules cases (200 SE + 150 runway + 150 non-US flat tax)
packages/
  schedule_se_2026/             # Standalone MIT 2026 Schedule SE calculator (zero private code)
results/
  leaderboard.json              # Machine-readable scores rebuilt by scripts/rebuild_all.py
  freelancecfo_prod_se_200_preds.jsonl
  raw/                          # Full raw model outputs, token counts, and cut_off flags
scripts/
  generate_se_100.py            # Stratified SE-100 generator
  rebuild_all.py                # Rebuilds leaderboard.json, docs/data.json, and charts
  run_gemini_api.py             # Hosted Gemini API runner (records candidates + thoughts tokens)
  run_vllm_awq_colab.py         # Colab vLLM 4-bit AWQ/W4A16 runner (SE-100 + Fix-Tested)
  run_open_models_colab.py      # Colab 4-bit NF4 runner (Given-90 baselines)
  eval_fcfo_prod.mjs            # Production computeSelfEmploymentTax 200-case check
docs/
  index.html                    # Interactive static explorer (GitHub Pages)
  data.json                     # Static explorer payload built by scripts/rebuild_all.py
  og-preview.png                # OpenGraph preview card
charts/
  leaderboard.png               # SE-100 leaderboard chart
  social_card_1.png             # Verbatim miss card (Gemini 3.1 Flash-Lite)
  social_card_2.png             # Verbatim miss card (Gemini 2.5 Flash)
  social_card_3.png             # Verbatim miss card (Gemma 4 12B IT)
tests/
  test_benchmark.py             # Unit tests and hand-worked Schedule SE reference checks
evaluate.py                     # Deterministic scorer (FINAL: and \boxed{} extraction)
generate_dataset.py             # Generator for dataset/fcfo_bench_500.jsonl
run.py                          # One-command OpenAI-compatible model runner
```

## License

MIT License (see [`LICENSE`](LICENSE)). All benchmark cases use synthetic numbers only; this repository contains zero real user records.
