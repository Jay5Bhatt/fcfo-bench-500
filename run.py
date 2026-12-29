#!/usr/bin/env python3
"""
Test any OpenAI-compatible model endpoint (local Ollama / LM Studio / vLLM or hosted API)
against FCFO-Bench-500 in one command. Reads API key ONLY from the environment.

Examples:
    python run.py --base-url http://localhost:11434/v1 --model qwen3:8b --limit 10
    OPENAI_API_KEY=sk-... python run.py --base-url https://api.openai.com/v1 --model gpt-4o-mini --limit 10
    python run.py --base-url http://localhost:1234/v1 --model my-model --suite se100 --out my_run.jsonl
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import evaluate


def load_suite(suite: str, limit: int | None):
    if suite == "se100":
        p = REPO / "dataset" / "se_freelancer_100.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if limit and limit < len(rows):
            # Balanced sample across below_cap, near_cap, above_cap in --limit quick mode
            blw = [r for r in rows if r.get("group") == "below_cap"]
            cap = [r for r in rows if r.get("group") == "near_cap"]
            abv = [r for r in rows if r.get("group") == "above_cap"]
            n_abv = max(1, round(limit * 0.4))
            n_blw = max(1, round(limit * 0.4))
            n_cap = max(0, limit - n_abv - n_blw)
            rows = blw[:n_blw] + cap[:n_cap] + abv[:n_abv]
        return rows, p
    p = REPO / "dataset" / "fcfo_bench_500.jsonl"
    all_rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    strat = all_rows[:30] + all_rows[200:230] + all_rows[350:380]
    if limit and limit < len(strat):
        per = max(1, limit // 3)
        strat = (all_rows[:per] + all_rows[200:200 + per] + all_rows[350:350 + per])[:limit]
    return strat, p


def call_chat(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int, temperature: float):
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "system",
                "content": "You are a careful financial calculator. Show your arithmetic steps clearly, then end with: FINAL: <number>",
            },
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice.get("message", {})
    text = (msg.get("content") or "").strip()
    finish = choice.get("finish_reason", "")
    usage = data.get("usage", {})
    out_toks = int(usage.get("completion_tokens", 0))
    return text, out_toks, (finish == "length")


def main():
    ap = argparse.ArgumentParser(description="Run FCFO-Bench-500 against any OpenAI-compatible endpoint.")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://localhost:11434/v1)")
    ap.add_argument("--model", required=True, help="Model ID served by the endpoint")
    ap.add_argument("--suite", choices=["se100", "given90"], default="se100", help="Benchmark suite (default: se100)")
    ap.add_argument("--limit", type=int, default=None, help="Quick mode: run only N balanced cases (e.g. --limit 10)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens (default: 2048)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key (optional for local endpoints)")
    ap.add_argument("--out", default=None, help="Optional output JSONL path")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    cases, ds_path = load_suite(args.suite, args.limit)
    safe_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.model)
    out_path = Path(args.out) if args.out else (REPO / f"run_{safe_slug}_{args.suite}.jsonl")

    print(f"Running {len(cases)} cases ({args.suite}) against {args.model} @ {args.base_url} (temp={args.temperature}, max_tokens={args.max_tokens})")
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as fout:
        for idx, c in enumerate(cases, 1):
            try:
                text, n_toks, cut_off = call_chat(args.base_url, api_key, args.model, c["prompt"], args.max_tokens, args.temperature)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")[:200]
                print(f"  [{idx}/{len(cases)}] HTTP {e.code} on {c['id']}: {body}", file=sys.stderr)
                text, n_toks, cut_off = "", 0, False
            except Exception as e:
                print(f"  [{idx}/{len(cases)}] ERROR on {c['id']}: {e}", file=sys.stderr)
                text, n_toks, cut_off = "", 0, False
            row = {
                "id": c["id"],
                "category": c["category"],
                "expected": c["expected"],
                "tolerance_abs": c["tolerance_abs"],
                "output": text,
                "output_tokens": n_toks,
                "max_new_tokens": args.max_tokens,
                "hit_token_limit": cut_off,
                "cut_off": cut_off,
            }
            if "group" in c:
                row["group"] = c["group"]
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            if idx % 5 == 0 or idx == len(cases):
                print(f"  progress: {idx}/{len(cases)} ({time.time() - t0:.1f}s)")

    print(f"\nSaved raw outputs to {out_path}\n--- SCORE ---")
    res = evaluate.score(ds_path, out_path, quiet=False)
    if args.suite == "se100":
        # Print group breakdown (below_cap / near_cap / above_cap)
        raw_rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        by_g = {"below_cap": [0, 0, 0], "near_cap": [0, 0, 0], "above_cap": [0, 0, 0]}
        for r in raw_rows:
            g = r.get("group", "unknown")
            if g not in by_g:
                continue
            by_g[g][1] += 1
            if r.get("cut_off"):
                by_g[g][2] += 1
                continue
            v, _ = evaluate.parse_answer(r["output"])
            if v is not None and abs(v - r["expected"]) <= r["tolerance_abs"]:
                by_g[g][0] += 1
        print("\nGroup breakdown (exact / total | cut_off):")
        for g, (ex, tot, tr) in by_g.items():
            if tot:
                print(f"  {g:12s}: {ex}/{tot} ({ex/tot*100:.1f}%) | cut_off={tr}")


if __name__ == "__main__":
    main()
