#!/usr/bin/env python3
"""
FCFO-Bench-500 Independent Deterministic Scorer (MIT License)
Scores a required JSONL predictions file ({"id": "SE-001", "prediction": 6616.45})
against dataset/fcfo_bench_500.jsonl using exact tolerance and 1% relative tolerance.
Never fabricates a passing score without an explicit predictions file.
"""
import argparse
import json
import re
from pathlib import Path


def extract_number(text):
    if isinstance(text, (int, float)):
        return float(text)
    cleaned = str(text).replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    return float(nums[-1]) if nums else None


def score(dataset_path: Path, preds_path: Path):
    gold = {}
    with dataset_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            gold[row["id"]] = row

    by_cat = {}
    seen_ids = set()
    max_abs_err = 0.0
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
            by_cat.setdefault(c, {"n": 0, "exact_pass": 0, "within_1pct": 0})
            by_cat[c]["n"] += 1
            val = extract_number(p.get("prediction"))
            exp = r["expected"]
            tol = r.get("tolerance_abs", 1.0)
            if val is not None:
                err = abs(val - exp)
                max_abs_err = max(max_abs_err, err)
                if err <= tol:
                    by_cat[c]["exact_pass"] += 1
                if err <= max(tol, abs(exp) * 0.01):
                    by_cat[c]["within_1pct"] += 1

    tot = sum(v["n"] for v in by_cat.values())
    ex = sum(v["exact_pass"] for v in by_cat.values())
    w1 = sum(v["within_1pct"] for v in by_cat.values())
    print(json.dumps({
        "predictions_file": preds_path.name,
        "evaluated": tot,
        "dataset_total": len(gold),
        "exact_pass_pct": round(ex / tot * 100, 2) if tot else 0.0,
        "within_1pct_pct": round(w1 / tot * 100, 2) if tot else 0.0,
        "max_abs_error": round(max_abs_err, 4),
        "by_category": by_cat,
    }, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(Path(__file__).parent / "dataset" / "fcfo_bench_500.jsonl"))
    ap.add_argument("--preds", required=True, help="Required JSONL predictions file")
    a = ap.parse_args()
    score(Path(a.dataset), Path(a.preds))
