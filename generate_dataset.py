#!/usr/bin/env python3
"""
Generate FCFO-Bench-500 (MIT License):
500 deterministic synthetic freelance tax & cashflow runway benchmark cases.
Uses the 2026 Schedule SE formula and SSA wage base ($184,500).
Categories:
  - us_2026_se_tax (200 cases): 2026 Schedule SE 92.35% net factor, 12.4% OASDI capped at $184,500 (2026 SSA), 2.9% Medicare
  - runway_days (150 cases): Tax-adjusted net runway formula ((cash - tax_reserve) / monthly_burn) * 30
    (synthetic benchmark formula; distinct from FreelanceCFO app src/lib/runway.ts which uses total cash on hand)
  - non_us_flat_tax (150 cases): Net profit * flat reserve % (non-US solo operators)
"""
import json
import random
from pathlib import Path


def generate():
    random.seed(2026)
    cases = []

    for i in range(1, 201):
        net = round(random.uniform(18000, 220000), 2)
        se_base = net * 0.9235
        oasdi = min(se_base, 184500.0) * 0.124
        medicare = se_base * 0.029
        expected = round(oasdi + medicare, 2)
        cases.append({
            "id": f"SE-{i:03d}",
            "category": "us_2026_se_tax",
            "inputs": {"net_profit_usd": net, "se_factor": 0.9235, "oasdi_cap_2026": 184500.0},
            "prompt": (
                f"A US sole proprietor freelancer has 2026 net self-employment profit of ${net:,.2f}. "
                f"Using 92.35% SE taxable factor, 12.4% Social Security up to the $184,500 2026 wage base, and 2.9% Medicare, "
                f"what is the exact self-employment tax in USD? Return ONLY the final dollar number."
            ),
            "expected": expected,
            "tolerance_abs": 1.0,
            "unit": "USD",
            "rule_citation": "Uses the 2026 Schedule SE formula and SSA wage base ($184,500): 92.35% net earnings; 12.4% OASDI up to $184,500 + 2.9% Medicare",
        })

    for i in range(1, 151):
        cash = round(random.uniform(4000, 85000), 2)
        burn = round(random.uniform(1500, 9500), 2)
        tax_res = round(random.uniform(500, cash * 0.35), 2)
        spendable = max(0.0, cash - tax_res)
        expected = round((spendable / burn) * 30.0, 1)
        cases.append({
            "id": f"RW-{i:03d}",
            "category": "runway_days",
            "inputs": {"cash_usd": cash, "tax_reserve_usd": tax_res, "monthly_burn_usd": burn},
            "prompt": (
                f"A freelancer has ${cash:,.2f} cash on hand, ${tax_res:,.2f} reserved for taxes, and monthly fixed expenses of ${burn:,.2f}. "
                f"Spendable cash is cash minus tax reserve, and runway days = (spendable / monthly_expenses) * 30. "
                f"What is the runway in days (1 decimal place)? Return ONLY the number."
            ),
            "expected": expected,
            "tolerance_abs": 0.5,
            "unit": "days",
            "rule_citation": "Tax-Adjusted Net Runway Formula (synthetic benchmark formula, distinct from app src/lib/runway.ts): ((cash - tax_reserve) / monthly_burn) * 30",
        })

    for i in range(1, 151):
        rev = round(random.uniform(1200, 28000), 2)
        exp = round(random.uniform(100, rev * 0.4), 2)
        rate = random.choice([15, 20, 22, 25, 28, 30, 32])
        expected = round((rev - exp) * (rate / 100.0), 2)
        cases.append({
            "id": f"NU-{i:03d}",
            "category": "non_us_flat_tax",
            "inputs": {"revenue_usd": rev, "expenses_usd": exp, "flat_rate_pct": rate},
            "prompt": (
                f"A non-US freelancer earned ${rev:,.2f} this month with ${exp:,.2f} deductible expenses and uses a {rate}% flat tax reserve on net profit. "
                f"How much should be set aside for taxes? Return ONLY the final dollar number."
            ),
            "expected": expected,
            "tolerance_abs": 1.0,
            "unit": "USD",
            "rule_citation": "Non-US Flat Reserve Formula: (revenue - deductible_expenses) * flat_rate",
        })

    out_dir = Path(__file__).parent / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fcfo_bench_500.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in cases:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(cases)} deterministic cases to {out_path}")


if __name__ == "__main__":
    generate()
