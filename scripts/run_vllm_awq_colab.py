#!/usr/bin/env python3
"""
Exact vLLM Colab GPU runner and prompts used for the SE-100 and Fix-Tested
open-weight runs in results/raw/ (4-bit AWQ / W4A16, temperature=0.0).
No API keys or secrets.

Usage:
    python scripts/run_vllm_awq_colab.py \
        --model Qwen/Qwen3-8B-AWQ \
        --slug qwen3_8b_nothink \
        --max-new-tokens 2048 \
        --enable-thinking false \
        --use-system \
        --do-fix-test
"""
import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "packages"))
from schedule_se_2026 import compute_schedule_se

SYSTEM_CALC = (
    "You are a careful financial calculator. Show your arithmetic steps clearly, "
    "then end with a final line formatted strictly as: FINAL: <number>"
)
SYSTEM_TOOL = (
    "You have access to one verified deterministic tool: CALL: calc_se_2026(<net_profit_usd>). "
    "Whenever the user asks for 2026 US self-employment tax, do not calculate by hand. "
    "Output ONLY: CALL: calc_se_2026(<number>)"
)
CALL_RE = re.compile(r"calc_se_2026\(\s*\$?\s*([\d,]+(?:\.\d+)?)\s*\)", re.IGNORECASE)


def run_batch(llm, tok, items, max_t, use_sys, sys_msg, enable_thinking):
    from vllm import SamplingParams

    prompts = []
    for c in items:
        q = c["prompt"]
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}] if use_sys else [{"role": "user", "content": q}]
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        try:
            p = tok.apply_chat_template(msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            p = tok.apply_chat_template(msgs, **kwargs)
        except Exception:
            merged = (sys_msg + "\n\n" + q) if use_sys else q
            p = tok.apply_chat_template([{"role": "user", "content": merged}], tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    sp = SamplingParams(temperature=0.0, max_tokens=max_t)
    outs = []
    for i in range(0, len(prompts), 25):
        outs.extend(llm.generate(prompts[i : i + 25], sp, use_tqdm=False))

    rows = []
    for c, o in zip(items, outs):
        comp = o.outputs[0]
        text = (comp.text or "").strip()
        hit = comp.finish_reason == "length"
        rec = {
            "id": c["id"],
            "category": c["category"],
            "expected": c["expected"],
            "tolerance_abs": c["tolerance_abs"],
            "output": text,
            "output_tokens": len(comp.token_ids),
            "max_new_tokens": max_t,
            "hit_token_limit": hit,
            "cut_off": hit,
        }
        if "group" in c:
            rec["group"] = c["group"]
        rows.append(rec)
    return rows


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--enable-thinking", choices=["none", "true", "false"], default="none")
    ap.add_argument("--use-system", action="store_true")
    ap.add_argument("--do-fix-test", action="store_true")
    ap.add_argument("--limit-mm-image-zero", action="store_true")
    ap.add_argument("--out-dir", default="results/raw")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM

    se100 = [json.loads(l) for l in (REPO / "dataset" / "se_freelancer_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    enable_thinking = None if args.enable_thinking == "none" else (args.enable_thinking == "true")

    major, _ = torch.cuda.get_device_capability(0)
    vllm_dtype = "bfloat16" if major >= 8 else "float16"
    max_len = min(8704, args.max_new_tokens + 512)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm_kwargs = dict(
        model=args.model,
        dtype=vllm_dtype,
        gpu_memory_utilization=0.90,
        max_model_len=max_len,
        trust_remote_code=True,
    )
    if args.limit_mm_image_zero:
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0}
    llm = LLM(**llm_kwargs)

    out_dir = Path(args.out_dir)
    eff_max_t = min(args.max_new_tokens, max_len - 512)
    t0 = time.time()
    se_rows = run_batch(llm, tok, se100, eff_max_t, args.use_system, SYSTEM_CALC, enable_thinking)
    write_jsonl(out_dir / f"{args.slug}_se100.jsonl", se_rows)
    print(f"Wrote {args.slug}_se100.jsonl ({len(se_rows)} rows, {time.time() - t0:.1f}s)")

    if args.do_fix_test:
        rules_items = []
        for c in se100:
            net = c["inputs"]["net_profit_usd"]
            rules_items.append({
                **c,
                "prompt": (
                    f"I am a US sole proprietor freelancer with ${net:,.2f} in 2026 Schedule C net business profit "
                    f"(single filer, no W-2 wages). Using the 2026 Schedule SE rules: 92.35% net earnings factor, "
                    f"12.4% Social Security up to the $184,500 wage base, and 2.9% uncapped Medicare (excluding Form 8959 Additional Medicare), "
                    f"what is my exact 2026 US self-employment tax in USD? Show your steps, then end with: FINAL: <number>"
                ),
            })
        rules_rows = run_batch(llm, tok, rules_items, eff_max_t, args.use_system, SYSTEM_CALC, enable_thinking)
        write_jsonl(out_dir / f"{args.slug}_fix_rules100.jsonl", rules_rows)

        tool_items = []
        for c in se100:
            net = c["inputs"]["net_profit_usd"]
            tool_items.append({
                **c,
                "prompt": (
                    f"I am a US sole proprietor freelancer with ${net:,.2f} in 2026 Schedule C net business profit "
                    f"(single filer, no W-2 wages). What is my exact 2026 US self-employment tax "
                    f"(Schedule SE Social Security + regular Medicare, excluding Form 8959 Additional Medicare) in USD?"
                ),
            })
        call_rows = run_batch(llm, tok, tool_items, 256, True, SYSTEM_TOOL, enable_thinking)
        for r in call_rows:
            m = CALL_RE.search(r["output"])
            if m:
                arg_val = float(m.group(1).replace(",", ""))
                ans = compute_schedule_se(arg_val, year=2026).total_se_tax
                r["tool_called"] = True
                r["tool_arg"] = arg_val
                r["output"] = r["output"] + f"\nTOOL_RESULT: {ans:.2f}\nFINAL: {ans:.2f}"
            else:
                r["tool_called"] = False
                r["tool_arg"] = None
        write_jsonl(out_dir / f"{args.slug}_fix_tool100.jsonl", call_rows)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
