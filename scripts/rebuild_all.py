#!/usr/bin/env python3
"""
FCFO-Bench-500 One-Command Reproducible Builder
Usage:
    python scripts/rebuild_all.py

Reads verified raw files in dataset/, results/raw/, and results/freelancecfo_prod_se_200_preds.jsonl
to deterministically rebuild:
  1. results/leaderboard.json
  2. docs/data.json
  3. charts/leaderboard.png          (1200x675, SE-100 grouped by Below/Near/Above cap)
  4. docs/og-preview.png             (1200x630 OpenGraph preview card)
  5. charts/social_card_1..3.png     (1080x1350 editorial cards)
"""
import json
import re
import sys
import textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import evaluate

DATASET_500 = REPO / "dataset" / "fcfo_bench_500.jsonl"
DATASET_SE100 = REPO / "dataset" / "se_freelancer_100.jsonl"
RAW_DIR = REPO / "results" / "raw"
RESULTS_DIR = REPO / "results"
CHARTS_DIR = REPO / "charts"
DOCS_DIR = REPO / "docs"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_REGISTRY = [
    # --- Current 2025/2026 models ---
    {
        "key": "gemini_3_flash_preview",
        "label": "Gemini 3 Flash (Preview)",
        "model_id": "gemini-3-flash-preview",
        "release_date": "2025-12-17",
        "era": "current",
        "family": "Google (Free API)",
        "compression": "Hosted API (default thinking)",
        "max_new_tokens": 24576,
        "temperature": 0.0,
        "se100_file": "gemini_3_flash_preview_se100.jsonl",
        "given_file": "gemini_3_flash_preview_given90.jsonl",
    },
    {
        "key": "gemini_31_flash_lite_thinking_on",
        "label": "Gemini 3.1 Flash-Lite (Think)",
        "model_id": "gemini-3.1-flash-lite",
        "release_date": "2026-05-07",
        "era": "current",
        "family": "Google (Free API)",
        "compression": "Hosted API (thinkingBudget=4096)",
        "max_new_tokens": 16384,
        "temperature": 0.0,
        "se100_file": "gemini_31_flash_lite_thinking_on_se100.jsonl",
        "given_file": "gemini_31_flash_lite_thinking_on_given90.jsonl",
    },
    {
        "key": "gemini_31_flash_lite",
        "label": "Gemini 3.1 Flash-Lite (No Think)",
        "model_id": "gemini-3.1-flash-lite",
        "release_date": "2026-05-07",
        "era": "current",
        "family": "Google (Free API)",
        "compression": "Hosted API (0 thought tok)",
        "max_new_tokens": 16384,
        "temperature": 0.0,
        "se100_file": "gemini_31_flash_lite_se100.jsonl",
        "given_file": "gemini_31_flash_lite_given90.jsonl",
        "fix_rules_file": "gemini_31_flash_lite_fix_rules100.jsonl",
        "fix_tool_file": "gemini_31_flash_lite_fix_tool100.jsonl",
    },
    {
        "key": "gemini_25_flash_default_thinking",
        "label": "Gemini 2.5 Flash (Default API)",
        "model_id": "gemini-2.5-flash",
        "release_date": "2025-06-17",
        "era": "current",
        "family": "Google (Free API)",
        "compression": "Hosted API (0 thought tok)",
        "max_new_tokens": 24576,
        "temperature": 0.0,
        "se100_file": "gemini_25_flash_default_thinking_se100.jsonl",
        "given_file": "gemini_25_flash_default_thinking_given90.jsonl",
    },
    {
        "key": "gemini_25_flash_thinking_off",
        "label": "Gemini 2.5 Flash (Think=0)",
        "model_id": "gemini-2.5-flash",
        "release_date": "2025-06-17",
        "era": "current",
        "family": "Google (Free API)",
        "compression": "Hosted API (think=0)",
        "max_new_tokens": 4096,
        "temperature": 0.0,
        "se100_file": "gemini_25_flash_thinking_off_se100.jsonl",
        "given_file": "gemini_25_flash_thinking_off_given90.jsonl",
        "fix_rules_file": "gemini_25_flash_thinking_off_fix_rules100.jsonl",
        "fix_tool_file": "gemini_25_flash_thinking_off_fix_tool100.jsonl",
    },
    {
        "key": "gemini_25_flash_lite_thinking_on",
        "label": "Gemini 2.5 Flash-Lite (Think)",
        "model_id": "gemini-2.5-flash-lite",
        "release_date": "2025-07-22",
        "era": "current",
        "family": "Google (Free API)",
        "compression": "Hosted API (thinkingBudget=4096)",
        "max_new_tokens": 16384,
        "temperature": 0.0,
        "se100_file": "gemini_25_flash_lite_thinking_on_se100.jsonl",
        "given_file": "gemini_25_flash_lite_thinking_on_given90.jsonl",
    },
    {
        "key": "gemini_25_flash_lite_thinking_off",
        "label": "Gemini 2.5 Flash-Lite (Think=0)",
        "model_id": "gemini-2.5-flash-lite",
        "release_date": "2025-07-22",
        "era": "current",
        "family": "Google (Free API)",
        "compression": "Hosted API (think=0)",
        "max_new_tokens": 4096,
        "temperature": 0.0,
        "se100_file": "gemini_25_flash_lite_thinking_off_se100.jsonl",
        "given_file": "gemini_25_flash_lite_thinking_off_given90.jsonl",
    },
    {
        "key": "gemma4_12b",
        "label": "Gemma 4 12B IT (QAT)",
        "model_id": "google/gemma-4-12B-it-qat-w4a16-ct",
        "release_date": "2026-05-23",
        "era": "current",
        "family": "Google (Open)",
        "compression": "4-bit QAT W4A16 (vLLM)",
        "max_new_tokens": 4096,
        "temperature": 0.0,
        "se100_file": "gemma4_12b_se100.jsonl",
        "given_file": "gemma4_12b_given90.jsonl",
    },
    {
        "key": "qwen35_9b_nothink",
        "label": "Qwen 3.5 9B (Think Off)",
        "model_id": "RedHatAI/Qwen3.5-9B-quantized.w4a16",
        "release_date": "2026-02-27",
        "era": "current",
        "family": "Qwen (Open)",
        "compression": "4-bit W4A16 (think off)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "se100_file": "qwen35_9b_nothink_se100.jsonl",
        "given_file": "qwen35_9b_nothink_given90.jsonl",
        "fix_rules_file": "qwen35_9b_nothink_fix_rules100.jsonl",
        "fix_tool_file": "qwen35_9b_nothink_fix_tool100.jsonl",
    },
    {
        "key": "olmo3_7b",
        "label": "OLMo 3 7B Instruct",
        "model_id": "kaitchup/Olmo-3-7B-Instruct-awq-w4a16-asym",
        "release_date": "2025-11-19",
        "era": "current",
        "family": "Ai2 (Open)",
        "compression": "4-bit W4A16 (vLLM)",
        "max_new_tokens": 4096,
        "temperature": 0.0,
        "se100_file": "olmo3_7b_se100.jsonl",
        "given_file": "olmo3_7b_given90.jsonl",
    },
    {
        "key": "deepseek_r1_0528_qwen3_8b",
        "label": "DeepSeek-R1-0528 Qwen3 8B",
        "model_id": "stelterlab/DeepSeek-R1-0528-Qwen3-8B-AWQ",
        "release_date": "2025-05-29",
        "era": "current",
        "family": "DeepSeek (Open)",
        "compression": "4-bit AWQ (vLLM)",
        "max_new_tokens": 8192,
        "temperature": 0.0,
        "se100_file": "deepseek_r1_0528_qwen3_8b_se100.jsonl",
        "given_file": "deepseek_r1_0528_qwen3_8b_given90.jsonl",
    },
    {
        "key": "qwen3_8b_think",
        "label": "Qwen 3 8B (Think On)",
        "model_id": "Qwen/Qwen3-8B-AWQ",
        "release_date": "2025-04-27",
        "era": "current",
        "family": "Qwen (Open)",
        "compression": "4-bit AWQ (think on)",
        "max_new_tokens": 8192,
        "temperature": 0.0,
        "se100_file": "qwen3_8b_think_se100.jsonl",
        "given_file": "qwen3_8b_think_given90.jsonl",
    },
    {
        "key": "qwen3_8b_nothink",
        "label": "Qwen 3 8B (Think Off)",
        "model_id": "Qwen/Qwen3-8B-AWQ",
        "release_date": "2025-04-27",
        "era": "current",
        "family": "Qwen (Open)",
        "compression": "4-bit AWQ (think off)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "se100_file": "qwen3_8b_nothink_se100.jsonl",
        "given_file": "qwen3_8b_nothink_given90.jsonl",
        "fix_rules_file": "qwen3_8b_nothink_fix_rules100.jsonl",
        "fix_tool_file": "qwen3_8b_nothink_fix_tool100.jsonl",
    },
    {
        "key": "qwen3_14b_nothink",
        "label": "Qwen 3 14B (Think Off)",
        "model_id": "Qwen/Qwen3-14B-AWQ",
        "release_date": "2025-04-27",
        "era": "current",
        "family": "Qwen (Open)",
        "compression": "4-bit AWQ (think off)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "se100_file": "qwen3_14b_nothink_se100.jsonl",
        "given_file": "qwen3_14b_nothink_given90.jsonl",
    },
    # --- Older 2024 comparison baselines ---
    {
        "key": "qwen25_14b",
        "label": "Qwen 2.5 14B (2024 Base)",
        "model_id": "Qwen/Qwen2.5-14B-Instruct-AWQ",
        "release_date": "2024-09-16",
        "era": "baseline",
        "family": "Qwen (Open Baseline)",
        "compression": "4-bit AWQ (vLLM)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "se100_file": "qwen25_14b_se100.jsonl",
        "given_file": "qwen25_14b_cot_2048.jsonl",
    },
    {
        "key": "qwen25_7b",
        "label": "Qwen 2.5 7B (2024 Base)",
        "model_id": "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "release_date": "2024-09-16",
        "era": "baseline",
        "family": "Qwen (Open Baseline)",
        "compression": "4-bit AWQ (vLLM)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "se100_file": "qwen25_7b_se100.jsonl",
        "given_file": "qwen25_7b_cot_2048.jsonl",
        "fix_rules_file": "qwen25_7b_fix_rules100.jsonl",
        "fix_tool_file": "qwen25_7b_fix_tool100.jsonl",
    },
    {
        "key": "mistral_7b_v03",
        "label": "Mistral 7B v0.3 (2024 Base)",
        "model_id": "solidrust/Mistral-7B-Instruct-v0.3-AWQ",
        "release_date": "2024-05-22",
        "era": "baseline",
        "family": "Mistral (Open Baseline)",
        "compression": "4-bit AWQ (vLLM)",
        "max_new_tokens": 2048,
        "temperature": 0.0,
        "se100_file": "mistral_7b_v03_se100.jsonl",
        "given_file": "mistral_7b_v03_cot_2048.jsonl",
    },
]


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


def load_mono(size: int, bold: bool = False):
    candidates = (
        [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\courbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\cour.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return load_font(size, bold=bold)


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


def load_raw_answers(raw_path: Path) -> dict:
    out = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        txt = r.get("output") or ""
        cut_off = bool(r.get("cut_off", r.get("hit_token_limit", False)))
        val, src = evaluate.parse_answer(txt)
        item = {
            "extracted": None if cut_off else val,
            "source": "none" if cut_off else src,
            "cut_off": cut_off,
            "output_tokens": int(r.get("output_tokens", 0)),
            "output": txt,
        }
        if r.get("candidates_tokens") is not None:
            item["candidates_tokens"] = int(r["candidates_tokens"])
        if r.get("thoughts_tokens") is not None:
            item["thoughts_tokens"] = int(r["thoughts_tokens"])
        out[r["id"]] = item
    return out


def build_headline(se100_rows: list[dict], fix_rows: list[dict]) -> tuple[str, str]:
    valid = [m for m in se100_rows if not m["excluded_over_5pct_cutoff"]]
    if not valid:
        return (
            "FCFO-Bench-500: 2026 Freelance Self-Employment Tax Benchmark",
            "100 synthetic US sole-proprietor self-employment tax questions across below-cap, near-cap, and above-cap profits.",
        )
    best = valid[0]
    worst = valid[-1]
    above_scores = [m["by_group"]["above_cap"]["exact_pct"] for m in valid if m.get("by_group") and "above_cap" in m["by_group"]]
    below_scores = [m["by_group"]["below_cap"]["exact_pct"] for m in valid if m.get("by_group") and "below_cap" in m["by_group"]]
    avg_above = round(sum(above_scores) / len(above_scores), 1) if above_scores else 0.0
    avg_below = round(sum(below_scores) / len(below_scores), 1) if below_scores else 0.0

    current_valid = [m for m in valid if m["era"] == "current"]
    if current_valid:
        curr_above = [m["by_group"]["above_cap"]["exact_pct"] for m in current_valid if m.get("by_group")]
        best_curr = current_valid[0]
        if max(curr_above) < 50.0:
            headline = (
                f"Across {len(valid)} AI models, average accuracy on 2026 freelance SE tax above the $184,500 cap is {avg_above:.1f}% "
                f"(vs. {avg_below:.1f}% below the cap)."
            )
        elif best_curr["exact_pct_of_evaluated"] >= 90.0:
            headline = (
                f"{best_curr['label']} scores {best_curr['exact']}/100 on 2026 freelance SE tax, while above-cap accuracy drops to {avg_above:.1f}% across all {len(valid)} tested models."
            )
        else:
            headline = (
                f"Best tested model ({best['label']}) gets {best['exact']}/100 on 2026 freelance SE tax; average above-cap accuracy across {len(valid)} models is {avg_above:.1f}%."
            )
    else:
        headline = f"Across {len(valid)} tested models, above-cap 2026 freelance SE tax accuracy averages {avg_above:.1f}%."

    sub = (
        f"100 synthetic Schedule SE questions (40 below the $184,500 cap, 20 within $2,000 of it, 40 above it), temp=0, zero rules given in prompt. "
        f"Best: {best['label']} ({best['exact']}/100). Worst: {worst['label']} ({worst['exact']}/100)."
    )
    if fix_rows:
        clean_fix = [f for f in fix_rows if f["alone"]["truncated"] == 0]
        f0 = clean_fix[0] if clean_fix else fix_rows[0]
        sub += f" Adding a standalone MIT Schedule SE calculator lifts {f0['label']} from {f0['alone']['exact']}/100 to {f0['with_tool']['exact']}/100."
    return headline, sub


def render_leaderboard_chart(lb: dict, out_path: Path):
    """Exact 1200x675 chart of SE-100 (Below 40 / Near 20 / Above 40) + Fix Tested. NO FreelanceCFO score on chart."""
    W, H = 1200, 675
    BG = (11, 15, 25)
    PANEL = (19, 26, 40)
    BORDER = (43, 55, 78)
    TEXT = (242, 245, 250)
    MUTED = (148, 163, 184)
    TEAL = (20, 184, 166)
    BLUE = (59, 130, 246)
    AMBER = (245, 158, 11)
    RED = (239, 68, 68)
    GREEN = (34, 197, 94)
    TRACK = (33, 43, 62)

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(25, bold=True)
    f_sub = load_font(13, bold=False)
    f_sec = load_font(15, bold=True)
    f_lbl = load_font(13, bold=True)
    f_sm = load_font(11, bold=False)
    f_mono = load_mono(12, bold=True)

    draw.text((36, 20), "FCFO-Bench-500: 2026 Freelance SE Tax Accuracy (100 Questions, No Rules Given)", fill=TEXT, font=f_title)
    draw.text((36, 53), lb["headline"], fill=TEAL, font=f_sub)

    # Main SE-100 panel + Right panel (Fix Tested + Legend)
    has_fix = bool(lb.get("fix_tested"))
    left_x1 = 835 if has_fix else 1164
    draw.rounded_rectangle((36, 82, left_x1, 616), radius=10, fill=PANEL, outline=BORDER, width=1)

    draw.text((54, 96), "SE-100 Exact Accuracy (within $1.00) by Profit Zone", fill=TEXT, font=f_sec)
    # Legend dots
    lx = 54
    for col, name in [(BLUE, "Below cap (40)"), (AMBER, "Near cap +/-$2k (20)"), (RED, "Above cap (40)")]:
        draw.rounded_rectangle((lx, 121, lx + 12, 133), radius=3, fill=col)
        draw.text((lx + 18, 119), name, fill=MUTED, font=f_sm)
        lx += 165

    models = lb["se_freelancer_100"][:11]
    n_rows = max(1, len(models))
    avail_h = 602 - 148
    row_h = min(44, max(32, avail_h // n_rows))
    bar_x0 = 328
    bar_x1 = left_x1 - 155
    bar_w = max(120, bar_x1 - bar_x0)

    y = 148
    for m in models:
        tag = "[25/26]" if m["era"] == "current" else "[Base]"
        draw.text((54, y + 2), f"{m['label']}", fill=TEXT, font=f_lbl)
        draw.text((54, y + 19), f"{tag} {m['release_date']} | {m['compression']}", fill=MUTED, font=f_sm)

        if m["excluded_over_5pct_cutoff"]:
            draw.rounded_rectangle((bar_x0, y + 6, bar_x1, y + 28), radius=4, fill=(28, 34, 48), outline=BORDER)
            draw.text((bar_x0 + 8, y + 10), f"Excluded: {m['truncated']}/100 cut off", fill=AMBER, font=f_sm)
            draw.text((bar_x1 + 10, y + 8), "Excl.", fill=MUTED, font=f_mono)
        else:
            g = m["by_group"] or {}
            b_pct = g.get("below_cap", {}).get("exact_pct", 0.0)
            n_pct = g.get("near_cap", {}).get("exact_pct", 0.0)
            a_pct = g.get("above_cap", {}).get("exact_pct", 0.0)
            bh = 7
            for idx_b, (pct_v, col_v) in enumerate([(b_pct, BLUE), (n_pct, AMBER), (a_pct, RED)]):
                by0 = y + 3 + idx_b * (bh + 3)
                draw.rounded_rectangle((bar_x0, by0, bar_x1, by0 + bh), radius=2, fill=TRACK)
                if pct_v > 0:
                    px = max(3, int(bar_w * (pct_v / 100.0)))
                    draw.rounded_rectangle((bar_x0, by0, bar_x0 + px, by0 + bh), radius=2, fill=col_v)
            draw.text(
                (bar_x1 + 10, y + 2),
                f"{m['exact']:2d}/100 ({m['exact_pct_of_evaluated']:4.1f}%)",
                fill=TEXT,
                font=f_mono,
            )
            draw.text(
                (bar_x1 + 10, y + 18),
                f"B:{b_pct:3.0f}% N:{n_pct:3.0f}% A:{a_pct:3.0f}%",
                fill=MUTED,
                font=f_sm,
            )
        y += row_h

    if has_fix:
        rx0, rx1 = 853, 1164
        draw.rounded_rectangle((rx0, 82, rx1, 616), radius=10, fill=PANEL, outline=BORDER, width=1)
        draw.text((rx0 + 18, 96), "The Fix, Tested (SE-100)", fill=TEXT, font=f_sec)
        draw.text((rx0 + 18, 118), "Same 100 questions, 3 setups:", fill=MUTED, font=f_sm)

        fy = 142
        for f in lb["fix_tested"][:3]:
            draw.text((rx0 + 18, fy), f["label"], fill=TEXT, font=f_lbl)
            fy += 20
            alone_lbl = f"1. Model alone ({f['alone']['truncated']} cut)" if f["alone"]["truncated"] else "1. Model alone"
            rules_lbl = f"2. + 2026 rules ({f['with_rules']['truncated']} cut)" if f["with_rules"]["truncated"] else "2. + 2026 rules"
            for step_lbl, pct, col_s in [
                (alone_lbl, f["alone"]["exact_pct"], RED if f["alone"]["exact_pct"] < 50 else AMBER),
                (rules_lbl, f["with_rules"]["exact_pct"], BLUE),
                ("3. + MIT calc tool", f["with_tool"]["exact_pct"], GREEN),
            ]:
                draw.text((rx0 + 18, fy), step_lbl, fill=MUTED, font=f_sm)
                draw.text((rx1 - 68, fy), f"{pct:5.1f}%", fill=TEXT, font=f_mono)
                bx0, bx1 = rx0 + 18, rx1 - 18
                draw.rounded_rectangle((bx0, fy + 15, bx1, fy + 22), radius=3, fill=TRACK)
                if pct > 0:
                    draw.rounded_rectangle((bx0, fy + 15, bx0 + max(4, int((bx1 - bx0) * pct / 100.0)), fy + 22), radius=3, fill=col_s)
                fy += 28
            fy += 14

        draw.rounded_rectangle((rx0 + 16, 540, rx1 - 16, 606), radius=8, fill=(17, 36, 46), outline=TEAL, width=1)
        draw.text((rx0 + 26, 548), "Standalone MIT Calculator", fill=TEAL, font=f_lbl)
        draw.text((rx0 + 26, 568), "packages/schedule_se_2026/", fill=TEXT, font=f_sm)
        draw.text((rx0 + 26, 585), "Zero private app code.", fill=MUTED, font=f_sm)

    draw.text(
        (36, 630),
        "2026 Schedule SE formula (92.35%, $184,500 SSA wage base, 12.4% SS, 2.9% Med). Temp=0, single run, hosted API (web off) + 4-bit AWQ/W4A16 open weights. Cut-offs tracked separately.",
        fill=MUTED,
        font=f_sm,
    )
    draw.text(
        (36, 648),
        "Try any profit + inspect raw outputs: https://jay5bhatt.github.io/fcfo-bench-500   |   Repo: github.com/Jay5Bhatt/fcfo-bench-500",
        fill=TEAL,
        font=f_sm,
    )

    img.save(out_path, format="PNG")
    assert img.size == (1200, 675)


def render_og_preview(lb: dict, out_path: Path):
    """Exact 1200x630 OpenGraph preview card for GitHub Pages."""
    W, H = 1200, 630
    img = Image.new("RGB", (W, H), (12, 18, 30))
    draw = ImageDraw.Draw(img)
    f_kicker = load_mono(18, bold=True)
    f_h1 = load_font(38, bold=True)
    f_sub = load_font(20, bold=False)
    f_lbl = load_font(18, bold=True)
    f_mono = load_mono(20, bold=True)

    draw.rounded_rectangle((32, 32, W - 32, H - 32), radius=16, fill=(19, 27, 42), outline=(45, 62, 88), width=2)
    draw.text((68, 64), "FCFO-BENCH-500 / 2026 SCHEDULE SE OPEN BENCHMARK", fill=(45, 212, 191), font=f_kicker)

    wrapped = textwrap.wrap(lb["headline"], width=44)[:3]
    y = 114
    for line in wrapped:
        draw.text((68, y), line, fill=(248, 250, 252), font=f_h1)
        y += 48

    draw.text((68, 286), "Top & Bottom Models on 100 Freelancer-Asked 2026 SE Tax Questions (No Rules Given):", fill=(148, 163, 184), font=f_sub)

    valid = [m for m in lb["se_freelancer_100"] if not m["excluded_over_5pct_cutoff"]]
    sample = (valid[:2] + valid[-2:]) if len(valid) >= 4 else valid[:4]
    cy = 334
    for m in sample:
        a_pct = m["by_group"]["above_cap"]["exact_pct"]
        b_pct = m["by_group"]["below_cap"]["exact_pct"]
        draw.rounded_rectangle((68, cy, W - 68, cy + 48), radius=8, fill=(28, 38, 58))
        draw.text((88, cy + 12), f"{m['label']} ({m['release_date']})", fill=(241, 245, 249), font=f_lbl)
        draw.text((612, cy + 12), f"All: {m['exact']:2d}/100 | Below: {b_pct:3.0f}% | Above: {a_pct:3.0f}%", fill=(94, 234, 212), font=f_mono)
        cy += 58

    draw.text((68, 566), "Type any profit & read raw outputs: jay5bhatt.github.io/fcfo-bench-500", fill=(203, 213, 225), font=f_mono)
    img.save(out_path, format="PNG")
    assert img.size == (1200, 630)


def pick_typical_case_for_model(cases_by_id: dict, answers_map: dict, target_group: str = "above_cap"):
    """Pick the case closest to the model's MEDIAN wrong error in target_group (never an extreme outlier)."""
    candidates = []
    for cid, ans in answers_map.items():
        c = cases_by_id.get(cid)
        if not c or c.get("group") != target_group:
            continue
        if ans.get("cut_off") or ans.get("extracted") is None:
            continue
        err = abs(ans["extracted"] - c["expected"])
        if err > c.get("tolerance_abs", 1.0):
            candidates.append((err, cid, c, ans))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    # Select median error case so we strictly report a typical mistake, never a cherry-picked worst outlier
    return candidates[len(candidates) // 2]


def extract_cap_quote(raw_text: str) -> str:
    """Pull one verbatim line mentioning a wage base/cap or the final calculation from raw output."""
    post = raw_text.split("</think>")[-1] if "</think>" in raw_text else raw_text
    lines = [l.strip() for l in post.splitlines() if l.strip()]
    for kw in ("176,100", "168,600", "160,200", "182,700", "184,500"):
        for l in lines:
            if kw in l:
                cleaned = re.sub(r"\s+", " ", l).strip()
                return cleaned[:165] + ("..." if len(cleaned) > 165 else "")
    for kw in ("wage base", "cap", "limit"):
        for l in lines:
            if kw in l.lower():
                cleaned = re.sub(r"\s+", " ", l).strip()
                return cleaned[:165] + ("..." if len(cleaned) > 165 else "")
    for l in reversed(lines):
        if "FINAL" in l.upper():
            return l[:165]
    return (lines[-1][:165] if lines else "(empty)")


def render_social_cards(lb: dict, cases_by_id: dict, answers_by_model: dict):
    """Item 10: Export 3 clearest typical results as exact 1080x1350 PNGs for X, Threads, Instagram."""
    valid = [m for m in lb["se_freelancer_100"] if not m["excluded_over_5pct_cutoff"]]
    # Choose up to 3 distinct models that have typical above-cap errors (prefer current 2025/26 models first)
    chosen = []
    ordered_pool = [m for m in valid if m["era"] == "current"] + [m for m in valid if m["era"] != "current"]
    for m in ordered_pool:
        picked = pick_typical_case_for_model(cases_by_id, answers_by_model.get(m["key"], {}), "above_cap")
        if picked is None:
            picked = pick_typical_case_for_model(cases_by_id, answers_by_model.get(m["key"], {}), "near_cap")
        if picked is not None:
            chosen.append((m, picked))
        if len(chosen) == 3:
            break

    # Fallback: if fewer than 3 models had errors (e.g. a model aced it!), show the best model's exact pass as card 3
    if len(chosen) < 3 and valid:
        for m in valid:
            if any(cm["key"] == m["key"] for cm, _ in chosen):
                continue
            amap = answers_by_model.get(m["key"], {})
            for cid, ans in amap.items():
                c = cases_by_id.get(cid)
                if c and c["group"] == "above_cap" and not ans["cut_off"] and ans["extracted"] is not None:
                    chosen.append((m, (abs(ans["extracted"] - c["expected"]), cid, c, ans)))
                    break
            if len(chosen) == 3:
                break

    f_tag = load_mono(22, bold=True)
    f_h1 = load_font(44, bold=True)
    f_h2 = load_font(28, bold=True)
    f_body = load_font(26, bold=False)
    f_quote = load_mono(21, bold=False)
    f_lbl = load_mono(20, bold=True)
    f_big = load_mono(48, bold=True)
    f_url = load_mono(16, bold=True)
    f_foot = load_font(20, bold=False)

    cards_meta = []
    for idx, (m, (err, cid, c, ans)) in enumerate(chosen, 1):
        W, H = 1080, 1350
        img = Image.new("RGB", (W, H), (11, 15, 25))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((44, 44, W - 44, H - 44), radius=24, fill=(19, 27, 42), outline=(45, 62, 88), width=2)

        draw.text((88, 90), f"FCFO-BENCH-500  /  TYPICAL RESULT #{idx}  /  {cid}", fill=(45, 212, 191), font=f_tag)
        draw.text((88, 142), f"{m['label']}", fill=(248, 250, 252), font=f_h1)
        draw.text((88, 200), f"Released {m['release_date']}  |  {m['compression']}  |  Above-cap score: {m['by_group']['above_cap']['exact']}/40", fill=(148, 163, 184), font=f_foot)

        # Question box
        draw.rounded_rectangle((88, 258, W - 88, 438), radius=14, fill=(28, 38, 58), outline=(56, 72, 102), width=1)
        draw.text((116, 282), "QUESTION ASKED (NO TAX RULES GIVEN):", fill=(148, 163, 184), font=f_lbl)
        q_txt = f"US sole proprietor freelancer with ${c['inputs']['net_profit_usd']:,.2f} in 2026 Schedule C net profit (single, no W-2). What is the exact 2026 self-employment tax?"
        qy = 320
        for line in textwrap.wrap(q_txt, width=54)[:3]:
            draw.text((116, qy), line, fill=(241, 245, 249), font=f_body)
            qy += 36

        # Comparison metrics
        pred = ans["extracted"]
        exp = c["expected"]
        diff = pred - exp
        is_exact = abs(diff) <= 1.0
        gap_str = "EXACT (<= $1)" if is_exact else f"{'+' if diff >= 0 else '-'}${abs(diff):,.2f}"
        gap_col = (52, 211, 153) if is_exact else (251, 191, 36)

        draw.rounded_rectangle((88, 472, 526, 650), radius=14, fill=(30, 41, 59))
        draw.text((116, 500), "MODEL ANSWERED", fill=(148, 163, 184), font=f_lbl)
        draw.text((116, 548), f"${pred:,.2f}", fill=((52, 211, 153) if is_exact else (248, 113, 113)), font=f_big)

        draw.rounded_rectangle((554, 472, W - 88, 650), radius=14, fill=(30, 41, 59))
        draw.text((582, 500), "EXACT 2026 SCHEDULE SE", fill=(148, 163, 184), font=f_lbl)
        draw.text((582, 548), f"${exp:,.2f}", fill=(52, 211, 153), font=f_big)

        draw.rounded_rectangle((88, 676, W - 88, 804), radius=14, fill=(38, 28, 20) if not is_exact else (16, 46, 36), outline=gap_col, width=2)
        draw.text((116, 700), "DOLLAR GAP (MEDIAN-TYPICAL ABOVE-CAP CASE FOR THIS MODEL)", fill=(203, 213, 225), font=f_lbl)
        draw.text((116, 738), gap_str, fill=gap_col, font=f_big)

        # Verbatim quote from model output
        draw.rounded_rectangle((88, 838, W - 88, 1084), radius=14, fill=(15, 23, 42), outline=(51, 65, 85), width=1)
        draw.text((116, 864), "VERBATIM EXCERPT FROM RAW MODEL OUTPUT:", fill=(94, 234, 212), font=f_lbl)
        quote = extract_cap_quote(ans["output"])
        qy = 908
        for line in textwrap.wrap(f'"{quote}"', width=58)[:4]:
            draw.text((116, qy), line, fill=(226, 232, 240), font=f_quote)
            qy += 34

        # Formula & source footer
        draw.text((88, 1126), "2026 Schedule SE: 92.35% net earnings | $184,500 SSA wage base | 12.4% SS + 2.9% Med", fill=(148, 163, 184), font=f_foot)
        draw.text((88, 1160), "Sources: ssa.gov/oact/cola/cbb.html  |  irs.gov/forms-pubs/about-schedule-se-form-1040", fill=(148, 163, 184), font=f_foot)
        draw.text((88, 1218), "Try your own profit & inspect full raw outputs:", fill=(203, 213, 225), font=f_h2)
        draw.text((88, 1258), f"jay5bhatt.github.io/fcfo-bench-500/#case={cid}&model={m['key']}", fill=(45, 212, 191), font=f_url)

        out_p = CHARTS_DIR / f"social_card_{idx}.png"
        img.save(out_p, format="PNG")
        assert img.size == (1080, 1350)
        cards_meta.append({"file": f"charts/social_card_{idx}.png", "model": m["key"], "case_id": cid, "dollar_gap": round(diff, 2)})
    return cards_meta


def main():
    ensure_cutoff_field()

    prod_se = evaluate.score(DATASET_500, RESULTS_DIR / "freelancecfo_prod_se_200_preds.jsonl", quiet=True)
    se100_cases = [json.loads(l) for l in DATASET_SE100.read_text(encoding="utf-8").splitlines() if l.strip()]
    cases_by_id = {c["id"]: c for c in se100_cases}

    se100_list = []
    given_list = []
    fix_list = []
    answers_by_model = {}

    for spec in MODEL_REGISTRY:
        sp = RAW_DIR / spec["se100_file"]
        if sp.exists():
            ss = evaluate.score(DATASET_SE100, sp, quiet=True)
            if ss["evaluated"] == 100:
                entry_s = {
                    "key": spec["key"],
                    "label": spec["label"],
                    "model_id": spec["model_id"],
                    "release_date": spec["release_date"],
                    "era": spec["era"],
                    "family": spec["family"],
                    "compression": spec["compression"],
                    "max_new_tokens": spec["max_new_tokens"],
                    "temperature": spec["temperature"],
                    "raw_file": f"results/raw/{spec['se100_file']}",
                    "excluded_over_5pct_cutoff": ss["truncated_pct"] > 5.0,
                    **ss,
                }
                se100_list.append(entry_s)
                answers_by_model[spec["key"]] = load_raw_answers(sp)

        gp = RAW_DIR / spec["given_file"]
        if gp.exists():
            gs = evaluate.score(DATASET_500, gp, quiet=True)
            if gs["evaluated"] == 90:
                entry_g = {
                    "key": spec["key"],
                    "label": spec["label"],
                    "model_id": spec["model_id"],
                    "release_date": spec["release_date"],
                    "era": spec["era"],
                    "family": spec["family"],
                    "compression": spec["compression"],
                    "max_new_tokens": spec["max_new_tokens"],
                    "temperature": spec["temperature"],
                    "raw_file": f"results/raw/{spec['given_file']}",
                    "excluded_over_5pct_cutoff": gs["truncated_pct"] > 5.0,
                    **gs,
                }
                given_list.append(entry_g)

        fr_name = spec.get("fix_rules_file")
        ft_name = spec.get("fix_tool_file")
        if fr_name and ft_name and (RAW_DIR / fr_name).exists() and (RAW_DIR / ft_name).exists() and sp.exists():
            s_alone = evaluate.score(DATASET_SE100, sp, quiet=True)
            s_rules = evaluate.score(DATASET_SE100, RAW_DIR / fr_name, quiet=True)
            s_tool = evaluate.score(DATASET_SE100, RAW_DIR / ft_name, quiet=True)
            if s_alone["evaluated"] == 100 and s_rules["evaluated"] == 100 and s_tool["evaluated"] == 100:
                tool_rows = [json.loads(l) for l in (RAW_DIR / ft_name).read_text(encoding="utf-8").splitlines() if l.strip()]
                called_n = sum(1 for r in tool_rows if r.get("tool_called"))
                fix_list.append({
                    "key": spec["key"],
                    "label": spec["label"],
                    "model_id": spec["model_id"],
                    "alone": {"exact": s_alone["exact"], "evaluated": s_alone["evaluated"], "exact_pct": s_alone["exact_pct_of_evaluated"], "truncated": s_alone["truncated"]},
                    "with_rules": {"exact": s_rules["exact"], "evaluated": s_rules["evaluated"], "exact_pct": s_rules["exact_pct_of_evaluated"], "truncated": s_rules["truncated"], "raw_file": f"results/raw/{fr_name}"},
                    "with_tool": {"exact": s_tool["exact"], "evaluated": s_tool["evaluated"], "total": s_tool["evaluated"], "exact_pct": s_tool["exact_pct_of_evaluated"], "truncated": s_tool["truncated"], "raw_file": f"results/raw/{ft_name}"},
                    "tool_called_count": called_n,
                })

    se100_list.sort(key=lambda x: (1 if x["excluded_over_5pct_cutoff"] else 0, -x["exact_pct_of_evaluated"], -x["within_1pct_pct"], x["label"]))
    given_list.sort(key=lambda x: (1 if x["excluded_over_5pct_cutoff"] else 0, -x["exact_pct_of_evaluated"], -x["within_1pct_pct"], x["label"]))

    headline, subheadline = build_headline(se100_list, fix_list)

    lb = {
        "benchmark": "FCFO-Bench-500",
        "version": "3.0",
        "tax_year": 2026,
        "headline": headline,
        "subheadline": subheadline,
        "notes": {
            "v1_disclosure": "v1 capped Qwen2.5-7B at 190 new tokens and DeepSeek-R1-Distill-Qwen-7B at 384 new tokens, cutting off worked solutions before the final answer. All current runs give 2,048 to 24,576 new tokens at temperature 0, publish full raw outputs with token counts and cut_off flags, and count cut-offs separately.",
            "gemini_thinking_note": "Hosted Gemini API runs record candidates_tokens (visible output) and thoughts_tokens (internal thinking) separately, with gemini-2.5-flash tested both with default API config and explicit thinkingBudget=0 (both returned 0 thought tokens at temperature 0).",
            "cutoff_exclusion_rule": "Any model run with >5.0% cut-off answers is marked excluded_over_5pct_cutoff=true and excluded from summary rankings while keeping its raw JSONL published.",
            "runway_formula_note": "The runway_days category in Given-90 uses a synthetic Tax-Adjusted Net Runway formula ((cash - tax_reserve) / monthly_expenses * 30). It is not FreelanceCFO's production src/lib/runway.ts formula.",
            "limits": "Synthetic inputs, one tax (2026 US Schedule SE self-employment tax excluding Form 8959 Additional Medicare), one tax year, single deterministic run (temperature 0), web search off, open-weight models run in 4-bit AWQ/W4A16 quantization (SE-100) and 4-bit NF4 quantization (Given-90 baselines).",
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
            "note": "Reference answers checked against production computeSelfEmploymentTax: 200 of 200. Omitted from the comparison chart.",
        },
        "se_freelancer_100": se100_list,
        "given_rules_90": given_list,
        "fix_tested": fix_list,
    }

    cards_meta = render_social_cards(lb, cases_by_id, answers_by_model)
    lb["social_cards"] = cards_meta

    lb_path = RESULTS_DIR / "leaderboard.json"
    lb_path.write_text(json.dumps(lb, indent=2), encoding="utf-8")

    # Build docs/data.json for interactive GitHub Pages page
    featured_case_id = cards_meta[0]["case_id"] if cards_meta else se100_cases[-1]["id"]
    featured_model_key = cards_meta[0]["model"] if cards_meta else (se100_list[0]["key"] if se100_list else None)
    docs_models = []
    for m in se100_list:
        dm = {
            "key": m["key"],
            "label": m["label"],
            "model_id": m["model_id"],
            "release_date": m["release_date"],
            "era": m["era"],
            "compression": m["compression"],
            "evaluated": m["evaluated"],
            "total": m["evaluated"],
            "exact": m["exact"],
            "exact_pct": m["exact_pct_of_evaluated"],
            "cut_off": m["truncated"],
            "excluded_over_5pct_cutoff": m["excluded_over_5pct_cutoff"],
            "p10_abs_error": m["se_p10_abs_error"],
            "median_abs_error": m["se_median_abs_error"],
            "p90_abs_error": m["se_p90_abs_error"],
            "max_abs_error": m["se_max_abs_error"],
            "avg_output_tokens": m["avg_output_tokens"],
            "groups": m["by_group"],
        }
        if m.get("avg_candidates_tokens") is not None:
            dm["avg_candidates_tokens"] = m["avg_candidates_tokens"]
        if m.get("avg_thoughts_tokens") is not None:
            dm["avg_thoughts_tokens"] = m["avg_thoughts_tokens"]
        docs_models.append(dm)

    docs_cases = [
        {
            "id": c["id"],
            "group": c["group"],
            "net_profit_usd": c["inputs"]["net_profit_usd"],
            "se_base_usd": c["inputs"]["se_base_usd"],
            "expected": c["expected"],
            "prompt": c["prompt"],
        }
        for c in se100_cases
    ]
    docs_bundle = {
        "version": lb["version"],
        "tax_year": 2026,
        "headline": headline,
        "subheadline": subheadline,
        "featured_case_id": featured_case_id,
        "featured_model_key": featured_model_key,
        "models": docs_models,
        "fix_tested": fix_list,
        "cases": docs_cases,
        "answers": answers_by_model,
    }
    docs_data_path = DOCS_DIR / "data.json"
    docs_data_path.write_text(json.dumps(docs_bundle, separators=(",", ":")), encoding="utf-8")

    render_leaderboard_chart(lb, CHARTS_DIR / "leaderboard.png")
    render_og_preview(lb, DOCS_DIR / "og-preview.png")

    print(
        f"OK: rebuilt {lb_path.name} ({len(se100_list)} SE-100 models, {len(given_list)} Given-90 models, {len(fix_list)} fix comparisons), "
        f"docs/data.json ({docs_data_path.stat().st_size // 1024} KB), charts/leaderboard.png (1200x675), docs/og-preview.png (1200x630), "
        f"and {len(cards_meta)} social cards (1080x1350)."
    )


if __name__ == "__main__":
    main()
