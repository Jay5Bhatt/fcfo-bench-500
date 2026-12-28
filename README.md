# FCFO-Bench-500: Open Benchmark for Freelance Tax and Cashflow Runway Math

An open-source (MIT), deterministic, 2026 IRS-verified 500-case evaluation suite testing how accurately language models calculate self-employment tax, spendable runway, and non-US flat tax reserves for solo freelancers.

Built while building [FreelanceCFO](https://freelancecfo.online).

![FCFO-Bench-500 Multi-Model Leaderboard](charts/fcfo_bench500_leaderboard_chart.png)

## Headline Finding (Dec 28, 2026)

Even with explicit **step-by-step Chain-of-Thought**, `Qwen/Qwen2.5-7B-Instruct` scored:
- **93.3% exact (`28/30`)** on simple 1-step non-US flat percentage reserves
- **40.0% exact (`12/30`)** on 2-step spendable cash runway days
- **0.0% exact (`0/30`, `0/30` within 1%)** on 2026 US IRS Schedule SE tax (`92.35%` net earnings factor + `$176,100` SSA OASDI wage base cap + `12.4%` Social Security + `2.9%` Medicare)

By contrast, FreelanceCFO runs deterministic tax and runway math in code (500/500 exact, 100.0%), and Lance answers user questions by reading those verified numbers rather than guessing arithmetic in token space (PR `#439` real-model eval: 0 wrong money figures across all 4 eval rounds at `$0.0018` per run).

## Multi-Model Leaderboard

| System | Mode | Overall Exact (`<= $1` / `<= 0.5d`) | Overall Within 1% | US 2026 SE Tax | Runway Days | Non-US Flat Tax | Result File |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FreelanceCFO Deterministic Engine + Lance** | Tool-grounded | **100.0%** (`500/500`) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | `evaluate.py` |
| `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) | Step-by-step CoT (`n=90`) | `44.4%` (`40/90`) | `48.9%` (`44/90`) | `0.0%` (`0/30`) | `40.0%` (`12/30`) | `93.3%` (`28/30`) | `results/qwen25_7b_direct_and_cot.json` |
| `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) | Direct (`n=90`) | `0.0%` (`0/90`) | `1.1%` (`1/90`) | `0.0%` (`0/30`) | `0.0%` (`0/30`) | `0.0%` (`0/30`) | `results/qwen25_7b_direct_and_cot.json` |
| `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4) | Direct (`n=150`) | `0.0%` (`0/150`) | `2.0%` (`3/150`) | `0.0%` (`0/50`) | `0.0%` (`0/50`) | `0.0%` (`0/50`) | `results/qwen25_3b_direct.json` |

## Dataset Breakdown (`dataset/fcfo_bench_500.jsonl`)

| Category | Cases | Deterministic Rule and Primary Source |
| :--- | :---: | :--- |
| `us_2026_se_tax` | 200 | IRS Schedule SE (2026) and SSA 2026 OASDI wage base (`$176,100`): `se_base = net * 0.9235`, `tax = min(se_base, 176100) * 0.124 + se_base * 0.029` |
| `runway_days` | 150 | `((cash - tax_reserve) / monthly_burn) * 30` (1 decimal place) |
| `non_us_flat_tax` | 150 | `(revenue - deductible_expenses) * flat_rate` |

## Reproduce Locally

```bash
python generate_dataset.py
python evaluate.py --dataset dataset/fcfo_bench_500.jsonl
```

Score your own model predictions (`{"id": "SE-001", "prediction": "6616.45"}`):

```bash
python evaluate.py --dataset dataset/fcfo_bench_500.jsonl --preds your_preds.jsonl
```

PRs adding frontier models (GPT, Claude, Gemini, Llama, DeepSeek) with reproducible prediction JSONL files are welcome.

## Privacy and License

All 500 cases are deterministically generated with fixed seed `2026`. Zero user financial data is included. Released under the MIT License (`LICENSE`).
