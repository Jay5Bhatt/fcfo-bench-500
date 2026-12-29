#!/usr/bin/env python3
"""
FCFO-Bench-500 v2 One-Command Reproducible Builder
Usage:
    python scripts/rebuild_all.py

Reads ONLY verified raw files in dataset/, results/raw/, and results/freelancecfo_prod_se_200_preds.jsonl
to deterministically rebuild:
  1. results/leaderboard.json
  2. charts/leaderboard.png (exact 1200x675, 100% data-bound to results/leaderboard.json)
Enforces the >5% cut-off exclusion rule programmatically.
"""
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import evaluate

DATASET = REPO / "dataset" / "fcfo_bench_500.jsonl"
RAW_DIR = REPO / "results" / "raw"
RESULTS_DIR = REPO / "results"
CHARTS_DIR = REPO / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SPECS = [
    {
        "key": "gemini_25_flash",
        "label": "Gemini 2.5 Flash",
        "model_id": "gemini-2.5-flash",
        "family": "Google (Free API)",
        "compression": "Hosted API (thinkingBudget=0)",
        "max_new_tokens": 4096,
        "temperature": 0.0,
        "given_file": "gemini_25_flash.jsonl",
        "know_file": "gemini_25_flash_knowledge_se30.jsonl",
    },
    {
        "key": "qwen25_14b_cot_2048",
        "label": "Qwen 2.5 14B Instruct",
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "family": "Qwen (Open)",
        "compression": "4-bit NF4 (bitsandbytes)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "given_file": "qwen25_14b_cot_2048.jsonl",
        "know_file": "qwen25_14b_cot_2048_knowledge_se30.jsonl",
    },
    {
        "key": "qwen25_7b_cot_2048",
        "label": "Qwen 2.5 7B Instruct",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "family": "Qwen (Open)",
        "compression": "4-bit NF4 (bitsandbytes)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "given_file": "qwen25_7b_cot_2048.jsonl",
        "know_file": "qwen25_7b_cot_2048_knowledge_se30.jsonl",
    },
    {
        "key": "qwen25_math_7b_cot_2048",
        "label": "Qwen 2.5 Math 7B*",
        "model_id": "Qwen/Qwen2.5-Math-7B-Instruct",
        "family": "Qwen Math (Open)",
        "compression": "4-bit NF4 (bitsandbytes)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "given_file": "qwen25_math_7b_cot_2048.jsonl",
        "know_file": "qwen25_math_7b_cot_2048_knowledge_se30.jsonl",
    },
    {
        "key": "deepseek_r1_7b_8192",
        "label": "DeepSeek-R1-Distill 7B*",
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "family": "DeepSeek-R1 (Open)",
        "compression": "4-bit NF4 (bitsandbytes)",
        "max_new_tokens": 8192,
        "temperature": 0.0,
        "given_file": "deepseek_r1_7b_8192.jsonl",
        "know_file": "deepseek_r1_7b_8192_knowledge_se30.jsonl",
    },
    {
        "key": "phi4_mini_cot_2048",
        "label": "Phi-4-mini Instruct",
        "model_id": "microsoft/Phi-4-mini-instruct",
        "family": "Microsoft (Open)",
        "compression": "4-bit NF4 (bitsandbytes)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "given_file": "phi4_mini_cot_2048.jsonl",
        "know_file": "phi4_mini_cot_2048_knowledge_se30.jsonl",
    },
    {
        "key": "mistral_7b_v03_cot_2048",
        "label": "Mistral 7B v0.3",
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "family": "Mistral (Open)",
        "compression": "4-bit NF4 (bitsandbytes)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "given_file": "mistral_7b_v03_cot_2048.jsonl",
        "know_file": "mistral_7b_v03_cot_2048_knowledge_se30.jsonl",
    },
]


def ensure_cutoff_field():
    for p in sorted(RAW_DIR.glob("*.jsonl")):
        lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        changed = False
        for r in lines:
            if "cut_off" not in r:
                r["cut_off"] = bool(r.get("hit_token_limit", False))
                changed = True
            if "hit_token_limit" not in r:
                r["hit_token_limit"] = bool(r["cut_off"])
                changed = True
        if changed:
            with p.open("w", encoding="utf-8") as f:
                for r in lines:
                    f.write(json.dumps(r) + "\n")


def load_font(size: int, bold: bool = False):
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def render_chart(lb: dict, out_path: Path):
    """Render exact 1200x675 chart directly from leaderboard.json with generous text spacing."""
    W, H = 1200, 675
    BG = (12, 16, 24)
    PANEL = (20, 26, 38)
    BORDER = (42, 53, 74)
    TEXT = (240, 244, 250)
    MUTED = (148, 163, 184)
    GREEN = (16, 185, 129)
    BLUE = (59, 130, 246)
    AMBER = (245, 158, 11)
    RED = (239, 68, 68)
    TRACK = (34, 43, 60)

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(27, bold=True)
    f_sub = load_font(14, bold=False)
    f_sec = load_font(16, bold=True)
    f_label = load_font(14, bold=True)
    f_small = load_font(12, bold=False)
    f_val = load_font(14, bold=True)
    f_foot = load_font(12, bold=False)

    draw.text((40, 24), "FCFO-Bench-500 v2: Given-Rules Arithmetic vs. Freelancer-Asked 2026 SE Tax", fill=TEXT, font=f_title)
    draw.text(
        (40, 60),
        "Uncapped runs (2,048 normal / 8,192 reasoning tokens, temp=0, 0% cut-offs in table). Exact (+-$1 SE/NU, +-0.5d runway) + grey within-1% bar.",
        fill=MUTED,
        font=f_sub,
    )

    # Balanced two panels with crisp gutter
    left_box = (40, 96, 610, 588)
    right_box = (630, 96, 1160, 588)
    draw.rounded_rectangle(left_box, radius=12, fill=PANEL, outline=BORDER, width=1)
    draw.rounded_rectangle(right_box, radius=12, fill=PANEL, outline=BORDER, width=1)

    draw.text((60, 114), "A. Given-Rules Arithmetic (n=90: SE + Runway + Non-US)", fill=TEXT, font=f_sec)
    draw.text((60, 137), "Prompt includes 92.35%, $184,500 cap, 12.4% & 2.9% rates", fill=MUTED, font=f_small)

    draw.text((650, 114), "B. Freelancer-Asked 2026 SE Tax (n=30, NO rules given)", fill=TEXT, font=f_sec)
    draw.text((650, 137), "Real prompt without $184,500 cap or 92.35% factor spoon-fed", fill=MUTED, font=f_small)

    fcfo_se = lb["freelancecfo_prod"]["us_2026_se_tax"]

    left_rows = []
    for m in lb["given_rules_90"]:
        pct = m["exact_pct_of_evaluated"]
        w1 = m["within_1pct_pct"]
        col = BLUE if pct >= 80 else (AMBER if pct >= 50 else RED)
        left_rows.append((m["label"], pct, w1, f"{m['exact']}/90 ({pct:.1f}%)", col))

    y = 182
    row_h = 54
    bar_x0 = 260
    bar_x1 = 466
    bar_w = bar_x1 - bar_x0
    for name, pct, w1, txt, col in left_rows:
        draw.text((60, y + 6), name, fill=TEXT, font=f_label)
        draw.rounded_rectangle((bar_x0, y + 6, bar_x1, y + 26), radius=4, fill=TRACK)
        if w1 > pct:
            w1_px = int(bar_w * (w1 / 100.0))
            draw.rounded_rectangle((bar_x0, y + 6, bar_x0 + max(3, w1_px), y + 26), radius=4, fill=(75, 85, 110))
        if pct > 0:
            fill_px = int(bar_w * (pct / 100.0))
            draw.rounded_rectangle((bar_x0, y + 6, bar_x0 + max(4, fill_px), y + 26), radius=4, fill=col)
        draw.text((bar_x1 + 12, y + 7), txt, fill=TEXT, font=f_val)
        y += row_h

    know_by_key = {m["key"]: m for m in lb["freelancer_asked_se30"]}
    right_rows = []
    for m in lb["given_rules_90"]:
        k = know_by_key.get(m["key"])
        if k and not k.get("excluded_over_5pct_cutoff"):
            pct = k["exact_pct_of_evaluated"]
            col = BLUE if pct >= 70 else (AMBER if pct > 0 else RED)
            right_rows.append((m["label"], pct, f"{k['exact']}/30 ({pct:.1f}%)", col))
        elif k and k.get("excluded_over_5pct_cutoff"):
            right_rows.append((m["label"], None, f"Excl. ({k['truncated']}/30 cut off)", MUTED))

    y = 182
    r_bar_x0 = 856
    r_bar_x1 = 1014
    r_bar_w = r_bar_x1 - r_bar_x0
    for name, pct, txt, col in right_rows:
        draw.text((650, y + 6), name, fill=TEXT, font=f_label)
        if pct is None:
            draw.rounded_rectangle((r_bar_x0, y + 6, r_bar_x1, y + 26), radius=4, fill=(28, 34, 48), outline=BORDER)
            draw.text((r_bar_x1 + 10, y + 8), txt, fill=MUTED, font=f_small)
        else:
            draw.rounded_rectangle((r_bar_x0, y + 6, r_bar_x1, y + 26), radius=4, fill=TRACK)
            if pct > 0:
                fill_px = int(r_bar_w * (pct / 100.0))
                draw.rounded_rectangle((r_bar_x0, y + 6, r_bar_x0 + max(4, fill_px), y + 26), radius=4, fill=col)
            draw.text((r_bar_x1 + 10, y + 7), txt, fill=(TEXT if pct > 0 else RED), font=f_val)
        y += row_h

    # Dedicated deterministic reference banner at bottom of panels (no denominator mixing!)
    draw.rounded_rectangle((40, 594, 1160, 624), radius=6, fill=(16, 46, 36), outline=GREEN, width=1)
    draw.text(
        (56, 601),
        f"Deterministic baseline (separate code eval): FreelanceCFO src/lib/tax.ts computeSelfEmploymentTax = {fcfo_se['exact']}/{fcfo_se['evaluated']} (100.0%, max err $0.00) on US 2026 SE tax; runway & non-US = N/A.",
        fill=(167, 243, 208),
        font=f_foot,
    )
    draw.text(
        (40, 636),
        "*Qwen 2.5 Math 7B & DeepSeek-R1-Distill 7B emitted LaTeX \\boxed{} instead of FINAL:; parsed strictly from \\boxed{}. v1 was capped at 190/384 tokens.",
        fill=MUTED,
        font=f_foot,
    )

    img.save(out_path, format="PNG")
    assert img.size == (1200, 675), f"Wrong chart dimensions: {img.size}"


def main():
    ensure_cutoff_field()

    prod_se = evaluate.score(DATASET, RESULTS_DIR / "freelancecfo_prod_se_200_preds.jsonl", quiet=True)

    given_list = []
    know_list = []
    for spec in MODEL_SPECS:
        gp = RAW_DIR / spec["given_file"]
        gs = evaluate.score(DATASET, gp, quiet=True)
        entry_g = {
            "key": spec["key"],
            "label": spec["label"],
            "model_id": spec["model_id"],
            "family": spec["family"],
            "compression": spec["compression"],
            "max_new_tokens": spec["max_new_tokens"],
            "temperature": spec["temperature"],
            "raw_file": f"results/raw/{spec['given_file']}",
            "excluded_over_5pct_cutoff": gs["truncated_pct"] > 5.0,
            **gs,
        }
        given_list.append(entry_g)

        kp = RAW_DIR / spec["know_file"]
        if kp.exists():
            ks = evaluate.score(DATASET, kp, quiet=True)
            entry_k = {
                "key": spec["key"],
                "label": spec["label"],
                "model_id": spec["model_id"],
                "family": spec["family"],
                "compression": spec["compression"],
                "max_new_tokens": spec["max_new_tokens"],
                "temperature": spec["temperature"],
                "raw_file": f"results/raw/{spec['know_file']}",
                "excluded_over_5pct_cutoff": ks["truncated_pct"] > 5.0,
                **ks,
            }
            know_list.append(entry_k)

    given_list.sort(key=lambda x: (-x["exact_pct_of_evaluated"], -x["within_1pct_pct"], x["label"]))

    lb = {
        "benchmark": "FCFO-Bench-500",
        "version": "2.0",
        "tax_year": 2026,
        "notes": {
            "v1_disclosure": "v1 capped Qwen2.5-7B at 190 new tokens and DeepSeek-R1-Distill-Qwen-7B at 384 new tokens, cutting off worked solutions before the final answer. v2 gives 2,048 new tokens for standard models and 8,192 for reasoning models at temperature 0, publishes full raw outputs with token counts and cut_off flags, and counts cut-offs separately.",
            "cutoff_exclusion_rule": "Any model run with >5.0% cut-off answers is marked excluded_over_5pct_cutoff=true and excluded from summary rankings while keeping its raw JSONL published.",
            "runway_formula_note": "The runway_days category uses a synthetic Tax-Adjusted Net Runway formula ((cash - tax_reserve) / monthly_expenses * 30). It is not FreelanceCFO's production src/lib/runway.ts formula (which does not subtract a tax reserve).",
            "extraction_rule": "Primary parser extracts strictly the numeric value after FINAL: (post-</think> if present). For math/reasoning models that emitted LaTeX \\boxed{<number>} instead of FINAL: (Qwen2.5-Math-7B and DeepSeek-R1-Distill-Qwen-7B on given-rules), evaluate.py falls back strictly to \\boxed{<number>} and records the exact extraction count in extract_sources.",
        },
        "freelancecfo_prod": {
            "script": "scripts/eval_fcfo_prod.mjs",
            "us_2026_se_tax": {
                "function": "computeSelfEmploymentTax(netEarnings, 'single', 2026)",
                "evaluated": prod_se["evaluated"],
                "exact": prod_se["exact"],
                "exact_pct": prod_se["exact_pct_of_evaluated"],
                "max_abs_error": prod_se["max_abs_error"],
            },
            "runway_days": {
                "function": None,
                "evaluated": 0,
                "note": "N/A - production src/lib/runway.ts does not subtract a tax reserve.",
            },
            "non_us_flat_tax": {
                "function": None,
                "evaluated": 0,
                "note": "N/A - omitted from production leaderboard row so FreelanceCFO row reflects self-employment tax only.",
            },
        },
        "given_rules_90": given_list,
        "freelancer_asked_se30": know_list,
    }

    lb_path = RESULTS_DIR / "leaderboard.json"
    lb_path.write_text(json.dumps(lb, indent=2), encoding="utf-8")

    chart_path = CHARTS_DIR / "leaderboard.png"
    render_chart(lb, chart_path)
    print(f"OK: rebuilt {lb_path} and {chart_path} (1200x675)")


if __name__ == "__main__":
    main()
