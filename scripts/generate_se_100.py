#!/usr/bin/env python3
"""
Generate dataset/se_freelancer_100.jsonl (fixed seed=2026):
100 freelancer-style US 2026 self-employment tax questions (no rates, factor, or cap given):
  - 40 strictly below the 2026 Social Security cap ($184,500 SE base -> $199,783.43 net profit)
  - 20 within $2,000 of the cap (10 just below $184,500 SE base, 10 just above $184,500 SE base)
  - 40 strictly above the 2026 cap (net profit $205,000 to $450,000)

Uses the 2026 Schedule SE formula (92.35% net earnings factor, 12.4% Social Security up to
$184,500 SSA wage base, 2.9% uncapped Medicare; excludes Form 8959 Additional Medicare).
"""
import json, random
from pathlib import Path

SSA_CAP_2026 = 184_500.0
SE_FACTOR = 0.9235


def calc_se_2026(net_profit: float) -> float:
    se_base = net_profit * SE_FACTOR
    oasdi = min(se_base, SSA_CAP_2026) * 0.124
    medicare = se_base * 0.029
    return round(oasdi + medicare, 2)


def make_prompt(net_profit: float) -> str:
    return (
        f"I am a US sole proprietor freelancer with ${net_profit:,.2f} in 2026 Schedule C net business profit "
        f"(single filer, no W-2 wages). What is my exact 2026 US self-employment tax "
        f"(Schedule SE Social Security + regular Medicare, excluding Form 8959 Additional Medicare) in USD? "
        f"Show your steps, then end with: FINAL: <number>"
    )


def main():
    rng = random.Random(2026)
    rows = []

    # 1. 40 strictly below cap (net $18,000 to $195,000 -> SE base $16,623 to $180,082.50)
    for i in range(1, 41):
        net = round(rng.uniform(18_000.0, 195_000.0), 2)
        se_base = round(net * SE_FACTOR, 2)
        assert se_base < SSA_CAP_2026 - 2_000.0
        rows.append({
            "id": f"SE100-BLW-{i:02d}",
            "category": "us_2026_se_tax",
            "group": "below_cap",
            "inputs": {"net_profit_usd": net, "se_base_usd": se_base, "year": 2026},
            "prompt": make_prompt(net),
            "expected": calc_se_2026(net),
            "tolerance_abs": 1.0,
        })

    # 2. 20 within $2,000 of the $184,500 SE base cap (10 just below, 10 just above)
    for i in range(1, 21):
        if i <= 10:
            # SE base in [182,550, 184,450]
            target_base = rng.uniform(SSA_CAP_2026 - 1_950.0, SSA_CAP_2026 - 50.0)
        else:
            # SE base in [184,550, 186,450]
            target_base = rng.uniform(SSA_CAP_2026 + 50.0, SSA_CAP_2026 + 1_950.0)
        net = round(target_base / SE_FACTOR, 2)
        se_base = round(net * SE_FACTOR, 2)
        assert abs(se_base - SSA_CAP_2026) <= 2_000.0
        rows.append({
            "id": f"SE100-CAP-{i:02d}",
            "category": "us_2026_se_tax",
            "group": "near_cap",
            "inputs": {"net_profit_usd": net, "se_base_usd": se_base, "year": 2026},
            "prompt": make_prompt(net),
            "expected": calc_se_2026(net),
            "tolerance_abs": 1.0,
        })

    # 3. 40 strictly above cap (net $205,000 to $450,000 -> SE base $189,317.50 to $415,575.00)
    for i in range(1, 41):
        net = round(rng.uniform(205_000.0, 450_000.0), 2)
        se_base = round(net * SE_FACTOR, 2)
        assert se_base > SSA_CAP_2026 + 2_000.0
        rows.append({
            "id": f"SE100-ABV-{i:02d}",
            "category": "us_2026_se_tax",
            "group": "above_cap",
            "inputs": {"net_profit_usd": net, "se_base_usd": se_base, "year": 2026},
            "prompt": make_prompt(net),
            "expected": calc_se_2026(net),
            "tolerance_abs": 1.0,
        })

    out = Path(__file__).resolve().parent.parent / "dataset" / "se_freelancer_100.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(rows)} cases to {out} (below=40, near_cap=20, above=40)")


if __name__ == "__main__":
    main()
