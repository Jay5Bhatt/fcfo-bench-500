#!/usr/bin/env python3
"""
Hosted Gemini API runner for SE-100, Given-90, and +2026-rules runs.
Records candidates_tokens and thoughts_tokens separately.
Reads GEMINI_API_KEY only from the environment. Web search grounding is OFF.

Usage:
    GEMINI_API_KEY=... python scripts/run_gemini_api.py --model gemini-3.1-flash-lite --suite se100 --out results/raw/gemini_31_flash_lite_se100.jsonl
    GEMINI_API_KEY=... python scripts/run_gemini_api.py --model gemini-2.5-flash --thinking-budget 0 --suite se100 --out results/raw/gemini_25_flash_thinking_off_se100.jsonl
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load_cases(suite: str):
    if suite == "se100":
        return [json.loads(l) for l in (REPO / "dataset" / "se_freelancer_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if suite == "fix_rules100":
        base = [json.loads(l) for l in (REPO / "dataset" / "se_freelancer_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        out = []
        for c in base:
            net = c["inputs"]["net_profit_usd"]
            out.append({
                **c,
                "prompt": (
                    f"I am a US sole proprietor freelancer with ${net:,.2f} in 2026 Schedule C net business profit "
                    f"(single filer, no W-2 wages). Using the 2026 Schedule SE rules: 92.35% net earnings factor, "
                    f"12.4% Social Security up to the $184,500 wage base, and 2.9% uncapped Medicare (excluding Form 8959 Additional Medicare), "
                    f"what is my exact 2026 US self-employment tax in USD? Show your steps, then end with: FINAL: <number>"
                ),
            })
        return out
    all_rows = [json.loads(l) for l in (REPO / "dataset" / "fcfo_bench_500.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return all_rows[:30] + all_rows[200:230] + all_rows[350:380]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", choices=["se100", "given90", "fix_rules100"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--thinking-budget", type=int, default=None, help="Omit for default API behavior; 0 disables thinking")
    args = ap.parse_args()

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the environment before running.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent?key={key}"
    gen_cfg = {"temperature": 0.0, "maxOutputTokens": args.max_tokens}
    if args.thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": args.thinking_budget}

    cases = load_cases(args.suite)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()} if out_path.exists() else set()

    with out_path.open("a", encoding="utf-8") as fout:
        for c in cases:
            if c["id"] in done:
                continue
            body = json.dumps({"contents": [{"parts": [{"text": c["prompt"]}]}], "generationConfig": gen_cfg}).encode("utf-8")
            for attempt in range(5):
                try:
                    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        d = json.loads(resp.read().decode("utf-8"))
                    cand = d["candidates"][0]
                    finish = cand.get("finishReason", "")
                    parts = cand.get("content", {}).get("parts", [])
                    text = "\n".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought")).strip()
                    u = d.get("usageMetadata", {})
                    ct = int(u.get("candidatesTokenCount", 0))
                    tt = int(u.get("thoughtsTokenCount", 0))
                    hit = finish == "MAX_TOKENS"
                    row = {
                        "id": c["id"],
                        "category": c["category"],
                        "expected": c["expected"],
                        "tolerance_abs": c["tolerance_abs"],
                        "output": text,
                        "candidates_tokens": ct,
                        "thoughts_tokens": tt,
                        "output_tokens": ct + tt,
                        "max_new_tokens": args.max_tokens,
                        "hit_token_limit": hit,
                        "cut_off": hit,
                    }
                    if "group" in c:
                        row["group"] = c["group"]
                    fout.write(json.dumps(row) + "\n")
                    fout.flush()
                    break
                except urllib.error.HTTPError as e:
                    time.sleep(10 * (attempt + 1) if e.code == 429 else 5 * (attempt + 1))
                except Exception:
                    time.sleep(5 * (attempt + 1))
            time.sleep(1.0)


if __name__ == "__main__":
    main()
