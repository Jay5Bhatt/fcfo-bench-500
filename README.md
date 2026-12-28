# FCFO-Bench-500: Open Benchmark for Freelance Tax and Cashflow Runway Math

An open-source (MIT), deterministic, 2026 IRS-verified 500-case evaluation suite testing how accurately language models calculate self-employment tax, spendable runway, and non-US flat tax reserves for solo freelancers.

Built while building [FreelanceCFO](https://freelancecfo.online).

![FCFO-Bench-500 Multi-Model Leaderboard](charts/fcfo_bench500_leaderboard_chart.png)

## Headline Finding (Dec 28, 2026)

Even with explicit **step-by-step Chain-of-Thought**, `Qwen/Qwen2.5-7B-Instruct` scored:
- **93.3% exact (`28/30`)** on simple 1-step non-US flat percentage reserves
- **40.0% exact (`12/30`)** on 2-step spendable cash runway days
- **0.0% exact (`0/30`, `0/30` within 1%)** on 2026 US IRS Schedule SE tax (`92.35%` net earnings factor + `$184,500` 2026 SSA OASDI wage base cap + `12.4%` Social Security + `2.9%` Medicare)

By contrast, FreelanceCFO's production TypeScript engine (`maharshi878/freelancecfo` `main`, `src/lib/tax.ts` `computeSelfEmploymentTax`) was independently executed in Node on all 500 cases (`results/freelancecfo_prod_engine_preds.jsonl`) and scored by `evaluate.py --preds`: **500/500 exact (`100.0%`, `max_abs_error: 0.0`)**. Note: for the 2 of 200 SE cases above the `$200,000` single-filer SE base, `FCFO-Bench-500` scores the Schedule SE portion (`socialSecurity + medicare`), while `src/lib/tax.ts` computes Form 8959 `0.9%` Additional Medicare separately. In PR `#439` real-model evals across 4 quarters, Lance had `0` wrong money figures at `$0.0018` per run.

## Multi-Model Leaderboard

| System | Mode | Overall Exact (`<= $1` / `<= 0.5d`) | Overall Within 1% | US 2026 SE Tax | Runway Days | Non-US Flat Tax | Result File |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FreelanceCFO Prod Engine (`src/lib/tax.ts`)** | Independent Node run (`n=500`) | **100.0%** (`500/500`) | **100.0%** | **100.0%** (`200/200`) | **100.0%** (`150/150`) | **100.0%** (`150/150`) | `results/freelancecfo_prod_engine_preds.jsonl` |
| `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) | Step-by-step CoT (`n=90`, 190 tok) | `44.4%` (`40/90`) | `48.9%` (`44/90`) | `0.0%` (`0/30`) | `40.0%` (`12/30`) | `93.3%` (`28/30`) | `results/qwen25_7b_direct_and_cot.json` |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (4-bit NF4) | Reasoning CoT (`n=90`, 384 tok cap) | `31.1%` (`28/90`) | `31.1%` (`28/90`) | `0.0%` (`0/30`) | `40.0%` (`12/30`) | `53.3%` (`16/30`) | `results/deepseek_r1_distill_qwen7b.json` |
| `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) | Direct (`n=90`) | `0.0%` (`0/90`) | `1.1%` (`1/90`) | `0.0%` (`0/30`) | `0.0%` (`0/30`) | `0.0%` (`0/30`) | `results/qwen25_7b_direct_and_cot.json` |

## Dataset Breakdown (`dataset/fcfo_bench_500.jsonl`)

| Category | Cases | Deterministic Rule and Primary Source |
| :--- | :---: | :--- |
| `us_2026_se_tax` | 200 | IRS Schedule SE (2026) and SSA 2026 OASDI wage base (`$184,500`, `ssa.gov/oact/cola/cbb.html`): `se_base = net * 0.9235`, `tax = min(se_base, 184500) * 0.124 + se_base * 0.029` |
| `runway_days` | 150 | `((cash - tax_reserve) / monthly_burn) * 30` (1 decimal place) |
| `non_us_flat_tax` | 150 | `(revenue - deductible_expenses) * flat_rate` |

## Reproduce Locally

```bash
python generate_dataset.py
python evaluate.py --dataset dataset/fcfo_bench_500.jsonl --preds results/freelancecfo_prod_engine_preds.jsonl
```

Score your own model predictions (`{"id": "SE-001", "prediction": "6616.45"}`):

```bash
python evaluate.py --dataset dataset/fcfo_bench_500.jsonl --preds your_preds.jsonl
```

PRs adding frontier models (GPT, Claude, Gemini, Llama, DeepSeek) with reproducible prediction JSONL files are welcome.

## Privacy and License

All 500 cases are deterministically generated with fixed seed `2026`. Zero user financial data is included. Released under the MIT License (`LICENSE`).
