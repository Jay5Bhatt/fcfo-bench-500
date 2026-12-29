#!/usr/bin/env python3
"""
Exact Colab GPU runner & prompts used to generate all 6 open-model raw JSONL files
in results/raw/ for FCFO-Bench-500 v2 (4-bit NF4, temperature=0.0, do_sample=False).
No API keys or secrets.

Models evaluated:
  - Qwen/Qwen2.5-14B-Instruct              (max_new_tokens=2048, use_system=True)
  - Qwen/Qwen2.5-7B-Instruct               (max_new_tokens=2048, use_system=True)
  - Qwen/Qwen2.5-Math-7B-Instruct          (max_new_tokens=2048, use_system=True)
  - deepseek-ai/DeepSeek-R1-Distill-Qwen-7B (max_new_tokens=8192, use_system=False)
  - microsoft/Phi-4-mini-instruct          (max_new_tokens=2048, use_system=True)
  - mistralai/Mistral-7B-Instruct-v0.3     (max_new_tokens=2048, use_system=False)

Usage:
    python scripts/run_open_models_colab.py --model Qwen/Qwen2.5-7B-Instruct --key qwen25_7b_cot_2048 --max-new-tokens 2048 --use-system
"""
import argparse, gc, json, os, random, time
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

SYSTEM_PROMPT = (
    "You are a careful financial calculator. Show your arithmetic steps clearly, "
    "then end with a final line formatted strictly as: FINAL: <number>"
)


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


def run_items(model, tok, items, max_t, bs, use_sys):
    import torch
    eos_ids = model.config.eos_token_id
    eos_set = {eos_ids} if isinstance(eos_ids, int) else (set(eos_ids) if isinstance(eos_ids, (list, tuple)) else set())
    if tok.eos_token_id is not None:
        eos_set.add(tok.eos_token_id)
    rows = []
    for i in range(0, len(items), bs):
        chunk = items[i : i + bs]
        prompts = []
        for c in chunk:
            msgs = (
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": c["prompt"]}]
                if use_sys
                else [{"role": "user", "content": c["prompt"]}]
            )
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        toks = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        plen = toks["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**toks, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, c in enumerate(chunk):
            gen_ids = out[j][plen:].tolist()
            n_toks, stopped_at_eos = 0, False
            for tid in gen_ids:
                if tid in eos_set or tid == tok.pad_token_id:
                    stopped_at_eos = True
                    break
                n_toks += 1
            hit = (n_toks >= max_t) and (not stopped_at_eos)
            text = tok.decode(gen_ids[:n_toks], skip_special_tokens=True).strip()
            rows.append({
                "id": c["id"],
                "category": c["category"],
                "expected": c["expected"],
                "tolerance_abs": c["tolerance_abs"],
                "output": text,
                "output_tokens": n_toks,
                "max_new_tokens": max_t,
                "hit_token_limit": hit,
                "cut_off": hit,
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--use-system", action="store_true")
    ap.add_argument("--out-dir", default="results/raw")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    major, _ = torch.cuda.get_device_capability(0)
    compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, dtype=compute_dtype, device_map="auto")
    model.eval()
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    given_90, know_30 = build_cases()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    g_rows = run_items(model, tok, given_90, args.max_new_tokens, args.batch_size, args.use_system)
    with (out_dir / f"{args.key}.jsonl").open("w", encoding="utf-8") as f:
        for r in g_rows:
            f.write(json.dumps(r) + "\n")

    k_rows = run_items(model, tok, know_30, args.max_new_tokens, args.batch_size, args.use_system)
    with (out_dir / f"{args.key}_knowledge_se30.jsonl").open("w", encoding="utf-8") as f:
        for r in k_rows:
            f.write(json.dumps(r) + "\n")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
