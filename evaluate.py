#!/usr/bin/env python3
"""
FCFO-Bench-500 Independent Deterministic Scorer (MIT License)
Supports TWO input JSONL formats:
  1. Raw LLM output JSONL ({"id", "output", "output_tokens", "cut_off"}):
     - Primary extraction: numeric value after "FINAL:" (post-</think> if present).
     - Strict fallback: LaTeX \\boxed{<number>} ONLY when "FINAL:" is absent (for math/reasoning
       models like DeepSeek-R1 and Qwen2.5-Math that default to \\boxed{}). Never guesses from prose.
     - Reports cut-off answers (cut_off=True without extracted answer) in their own
       "truncated" column, NEVER counted as wrong.
     - Reports completed answers missing both FINAL: and \\boxed{} in "no_final".
  2. Direct numeric predictions JSONL ({"id", "prediction"}):
     - Used for deterministic code engines (e.g., FreelanceCFO src/lib/tax.ts).
Never fabricates a passing score without an explicit --preds file.
"""
import argparse
import json
import re
from pathlib import Path

FINAL_RE = re.compile(r"FINAL\s*:\s*(?:\\boxed\{)?[\*_\`\}\\\s]*\$?\s*(-?[\d,]+(?:\.\d+)?)", re.IGNORECASE)
BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")


def parse_answer(output_text: str):
    """Extract numeric answer strictly from FINAL: (primary) or \\boxed{} (fallback)."""
    post = output_text.split("</think>")[-1] if "</think>" in output_text else output_text
    matches = FINAL_RE.findall(post)
    if matches:
        try:
            return float(matches[-1].replace(",", "")), "final"
        except ValueError:
            pass
    bmatches = BOXED_RE.findall(post)
    if bmatches:
        inner = (
            bmatches[-1]
            .replace(r"\!", "")
            .replace(r"\$", "")
            .replace("$", "")
            .replace(",", "")
            .replace(" ", "")
        )
        nm = re.search(r"(-?\d+(?:\.\d+)?)", inner)
        if nm:
            try:
                return float(nm.group(1)), "boxed"
            except ValueError:
                pass
    return None, "none"


def score(dataset_path: Path, preds_path: Path, quiet: bool = False):
    gold = {}
    with dataset_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                gold[row["id"]] = row

    by_cat = {}
    by_group = {}
    group_errors = {}
    seen_ids = set()
    abs_errors = []
    se_abs_errors = []
    is_raw_llm = False
    total_tokens = 0
    cand_tokens_list = []
    thought_tokens_list = []
    extract_sources = {"final": 0, "boxed": 0, "none": 0}
    raw_citations = {
        "cited_184500": 0,
        "cited_176100": 0,
        "cited_168600": 0,
        "cited_179300": 0,
        "mentioned_9235": 0,
    }

    with preds_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)
            cid = p["id"]
            if cid not in gold:
                raise ValueError(f"Unknown case id in predictions: {cid}")
            if cid in seen_ids:
                raise ValueError(f"Duplicate prediction for case id: {cid}")
            seen_ids.add(cid)
            r = gold[cid]
            c = r["category"]
            g = r.get("group")
            by_cat.setdefault(c, {
                "n": 0, "exact": 0, "within_1pct": 0, "wrong": 0, "truncated": 0, "no_final": 0
            })
            by_cat[c]["n"] += 1
            if g:
                by_group.setdefault(g, {
                    "n": 0, "exact": 0, "within_1pct": 0, "wrong": 0, "truncated": 0, "no_final": 0
                })
                by_group[g]["n"] += 1
                group_errors.setdefault(g, [])

            exp = r["expected"]
            tol = r.get("tolerance_abs", 1.0)

            if "output" in p:
                is_raw_llm = True
                out_text = p["output"] or ""
                total_tokens += int(p.get("output_tokens", 0))
                if p.get("candidates_tokens") is not None:
                    cand_tokens_list.append(int(p["candidates_tokens"]))
                if p.get("thoughts_tokens") is not None:
                    thought_tokens_list.append(int(p["thoughts_tokens"]))
                if c == "us_2026_se_tax":
                    if "184,500" in out_text or "184500" in out_text:
                        raw_citations["cited_184500"] += 1
                    if "176,100" in out_text or "176100" in out_text:
                        raw_citations["cited_176100"] += 1
                    if "168,600" in out_text or "168600" in out_text:
                        raw_citations["cited_168600"] += 1
                    if "179,300" in out_text or "179300" in out_text:
                        raw_citations["cited_179300"] += 1
                    if "92.35" in out_text or "0.9235" in out_text:
                        raw_citations["mentioned_9235"] += 1
                val, src = parse_answer(out_text)
                hit_limit = bool(p.get("cut_off", p.get("hit_token_limit", False)))
                if hit_limit:
                    extract_sources["none"] += 1
                    by_cat[c]["truncated"] += 1
                    if g:
                        by_group[g]["truncated"] += 1
                    continue
                extract_sources[src] += 1
                if val is None:
                    by_cat[c]["no_final"] += 1
                    if g:
                        by_group[g]["no_final"] += 1
                    continue
            else:
                raw_pred = p.get("prediction")
                val = float(raw_pred) if isinstance(raw_pred, (int, float)) else (
                    float(str(raw_pred).replace(",", "").strip()) if raw_pred is not None else None
                )
                if val is None:
                    by_cat[c]["no_final"] += 1
                    if g:
                        by_group[g]["no_final"] += 1
                    continue

            err = abs(val - exp)
            abs_errors.append(err)
            if c == "us_2026_se_tax":
                se_abs_errors.append(err)
            if g:
                group_errors[g].append(err)
            if err <= tol:
                by_cat[c]["exact"] += 1
                by_cat[c]["within_1pct"] += 1
                if g:
                    by_group[g]["exact"] += 1
                    by_group[g]["within_1pct"] += 1
            else:
                by_cat[c]["wrong"] += 1
                if g:
                    by_group[g]["wrong"] += 1
                if err <= max(tol, abs(exp) * 0.01):
                    by_cat[c]["within_1pct"] += 1
                    if g:
                        by_group[g]["within_1pct"] += 1

    tot = sum(v["n"] for v in by_cat.values())
    ex = sum(v["exact"] for v in by_cat.values())
    w1 = sum(v["within_1pct"] for v in by_cat.values())
    wr = sum(v["wrong"] for v in by_cat.values())
    tr = sum(v["truncated"] for v in by_cat.values())
    nf = sum(v["no_final"] for v in by_cat.values())
    completed = tot - tr
    abs_errors.sort()
    se_abs_errors.sort()

    def pct_val(arr, q, digits=2):
        if not arr:
            return None
        idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
        return round(arr[idx], digits)

    p10_err = pct_val(abs_errors, 0.10, 4) or 0.0
    med_err = round(abs_errors[len(abs_errors) // 2], 4) if abs_errors else 0.0
    p90_err = pct_val(abs_errors, 0.90, 4) or 0.0
    max_err = round(abs_errors[-1], 4) if abs_errors else 0.0
    se_p10_err = pct_val(se_abs_errors, 0.10, 2)
    se_med_err = round(se_abs_errors[len(se_abs_errors) // 2], 2) if se_abs_errors else None
    se_p90_err = pct_val(se_abs_errors, 0.90, 2)
    se_max_err = round(se_abs_errors[-1], 2) if se_abs_errors else None

    group_summary = {}
    for g, stats in by_group.items():
        errs = sorted(group_errors.get(g, []))
        n_g = stats["n"]
        comp_g = n_g - stats["truncated"]
        group_summary[g] = {
            **stats,
            "evaluated": n_g,
            "completed": comp_g,
            "exact_pct": round(stats["exact"] / n_g * 100, 2) if n_g else 0.0,
            "within_1pct_pct": round(stats["within_1pct"] / n_g * 100, 2) if n_g else 0.0,
            "median_abs_error": round(errs[len(errs) // 2], 2) if errs else None,
        }

    res = {
        "predictions_file": preds_path.name,
        "mode": "raw_llm_final_or_boxed" if is_raw_llm else "deterministic_numeric",
        "evaluated": tot,
        "completed_not_truncated": completed,
        "exact": ex,
        "exact_pct_of_evaluated": round(ex / tot * 100, 2) if tot else 0.0,
        "exact_pct_of_completed": round(ex / completed * 100, 2) if completed else 0.0,
        "within_1pct": w1,
        "within_1pct_pct": round(w1 / tot * 100, 2) if tot else 0.0,
        "wrong": wr,
        "truncated": tr,
        "truncated_pct": round(tr / tot * 100, 2) if tot else 0.0,
        "no_final": nf,
        "avg_output_tokens": round(total_tokens / tot, 1) if (is_raw_llm and tot) else None,
        "avg_candidates_tokens": round(sum(cand_tokens_list) / len(cand_tokens_list), 1) if cand_tokens_list else None,
        "avg_thoughts_tokens": round(sum(thought_tokens_list) / len(thought_tokens_list), 1) if thought_tokens_list else None,
        "p10_abs_error": p10_err,
        "median_abs_error": med_err,
        "p90_abs_error": p90_err,
        "max_abs_error": max_err,
        "se_p10_abs_error": se_p10_err,
        "se_median_abs_error": se_med_err,
        "se_p90_abs_error": se_p90_err,
        "se_max_abs_error": se_max_err,
        "extract_sources": extract_sources if is_raw_llm else None,
        "se_raw_citations": raw_citations if is_raw_llm else None,
        "by_category": by_cat,
        "by_group": group_summary if group_summary else None,
    }
    if not quiet:
        print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(Path(__file__).parent / "dataset" / "fcfo_bench_500.jsonl"))
    ap.add_argument("--preds", required=True, help="Required JSONL predictions or raw LLM output file")
    a = ap.parse_args()
    score(Path(a.dataset), Path(a.preds))
