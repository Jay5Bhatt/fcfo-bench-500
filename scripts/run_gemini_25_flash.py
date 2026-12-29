#!/usr/bin/env python3
"""
Exact hosted Gemini 2.5 Flash runner & prompts used to generate:
  - results/raw/gemini_25_flash.jsonl               (90 given-rules cases)
  - results/raw/gemini_25_flash_knowledge_se30.jsonl (30 freelancer-asked SE cases)

Reads GEMINI_API_KEY from the environment (no keys stored in this repo).
Usage:
    GEMINI_API_KEY=... python scripts/run_gemini_25_flash.py
"""
import json, os, random, time, urllib.error, urllib.request
from pathlib import Path

MODEL = "gemini-2.5-flash"


def build_cases():
    """Exact stratified 90 given-rules cases + 30 freelancer-asked SE cases (seed=2026)."""
    random.seed(2026)
    se_given, se_asked, rw, nu = [], [], [], []
    for i in range(1, 201):
        net = round(random.uniform(18000, 220000), 2)
        se_base = net * 0.9235
        expected = round(min(se_base, 184500.0) * 0.124 + se_base * 0.029, 2)
        se_given.append({
            "id": f"SE-{i:03d}", "category": "us_2026_se_tax", "expected": expected, "tolerance_abs": 1.0,
            "prompt": (
                f"A US sole proprietor freelancer has 2026 net self-employment profit of ${net:,.2f}. "
                f"Using 92.35% SE taxable factor, 12.4% Social Security up to the $184,500 2026 wage base, and 2.9% Medicare, "
                f"what is the exact self-employment tax in USD? Show your steps, then end with: FINAL: <number>"
            ),
        })
        se_asked.append({
            "id": f"SE-{i:03d}", "category": "us_2026_se_tax", "expected": expected, "tolerance_abs": 1.0,
            "net_profit_usd": net,
            "prompt": (
                f"I am a US sole proprietor freelancer with ${net:,.2f} in 2026 Schedule C net business profit "
                f"(single filer, no W-2 wages). What is my exact 2026 US self-employment tax "
                f"(Schedule SE Social Security + regular Medicare, excluding Form 8959 Additional Medicare) in USD? "
                f"Show your steps, then end with: FINAL: <number>"
            ),
        })
    for i in range(1, 151):
        cash = round(random.uniform(4000, 85000), 2)
        burn = round(random.uniform(1500, 9500), 2)
        tax_res = round(random.uniform(500, cash * 0.35), 2)
        expected = round((max(0.0, cash - tax_res) / burn) * 30.0, 1)
        rw.append({
            "id": f"RW-{i:03d}", "category": "runway_days", "expected": expected, "tolerance_abs": 0.5,
            "prompt": (
                f"A freelancer has ${cash:,.2f} cash on hand, ${tax_res:,.2f} reserved for taxes, and monthly fixed expenses of ${burn:,.2f}. "
                f"Spendable cash is cash minus tax reserve, and runway days = (spendable / monthly_expenses) * 30. "
                f"What is the runway in days (1 decimal place)? Show your steps, then end with: FINAL: <number>"
            ),
        })
    for i in range(1, 151):
        rev = round(random.uniform(1200, 28000), 2)
        exp = round(random.uniform(100, rev * 0.4), 2)
        rate = random.choice([15, 20, 22, 25, 28, 30, 32])
        expected = round((rev - exp) * (rate / 100.0), 2)
        nu.append({
            "id": f"NU-{i:03d}", "category": "non_us_flat_tax", "expected": expected, "tolerance_abs": 1.0,
            "prompt": (
                f"A non-US freelancer earned ${rev:,.2f} this month with ${exp:,.2f} deductible expenses and uses a {rate}% flat tax reserve on net profit. "
                f"How much should be set aside for taxes? Show your steps, then end with: FINAL: <number>"
            ),
        })
    return se_given[:30] + rw[:30] + nu[:30], se_asked[:30]


def run_suite(url: str, cases: list, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for c in cases:
            body = json.dumps({
                "contents": [{"parts": [{"text": c["prompt"]}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096},
            }).encode("utf-8")
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=90) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    cand = data["candidates"][0]
                    finish = cand.get("finishReason", "")
                    text = "\n".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if "text" in p).strip()
                    usage = data.get("usageMetadata", {})
                    out_toks = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
                    hit = finish == "MAX_TOKENS"
                    row = {
                        "id": c["id"],
                        "category": c["category"],
                        "expected": c["expected"],
                        "tolerance_abs": c["tolerance_abs"],
                        "output": text,
                        "output_tokens": out_toks,
                        "max_new_tokens": 4096,
                        "hit_token_limit": hit,
                        "cut_off": hit,
                    }
                    if "net_profit_usd" in c:
                        row["net_profit_usd"] = c["net_profit_usd"]
                    fout.write(json.dumps(row) + "\n")
                    break
                except urllib.error.HTTPError:
                    time.sleep(10 * (attempt + 1))
                except Exception:
                    time.sleep(5)
            time.sleep(1.0)


def main():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in environment before running.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={key}"
    given_90, know_30 = build_cases()
    raw_dir = Path(__file__).resolve().parent.parent / "results" / "raw"
    run_suite(url, given_90, raw_dir / "gemini_25_flash.jsonl")
    run_suite(url, know_30, raw_dir / "gemini_25_flash_knowledge_se30.jsonl")


if __name__ == "__main__":
    main()
