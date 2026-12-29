"""
Unit tests for FCFO-Bench-500 scorer, dataset formulas, and standalone MIT Schedule SE calculator.
Includes a full hand-worked Schedule SE (Form 1040) case verified step-by-step from IRS lines.
Run: python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "packages"))

import evaluate
from schedule_se_2026 import compute_schedule_se


class TestScheduleSEFormula(unittest.TestCase):
    def test_hand_worked_2026_above_cap(self):
        """
        Hand-worked IRS Schedule SE (Form 1040) for tax year 2026:
          Line 2  (Net Schedule C profit):                  $250,000.00
          Line 4a (Multiply by 92.35% = 0.9235):            $230,875.00
          Line 7  (2026 SSA wage base):                     $184,500.00
          Line 9  (Remaining SS cap with $0 W-2):           $184,500.00
          Line 10 (Social Security: min(230875, 184500)*0.124): $22,878.00
          Line 11 (Medicare: 230875 * 0.029):                $6,695.375 -> $6,695.38
          Line 12 (Total SE tax: 22878.00 + 6695.375):      $29,573.375 -> $29,573.38
          Line 13 (Deductible half: 29573.375 / 2):         $14,786.6875 -> $14,786.69
        """
        res = compute_schedule_se(250_000.0, w2_ss_wages=0.0, year=2026)
        self.assertEqual(res.se_taxable_earnings, 230_875.00)
        self.assertEqual(res.social_security_tax, 22_878.00)
        self.assertEqual(res.medicare_tax, 6_695.38)
        self.assertEqual(res.total_se_tax, 29_573.38)
        self.assertEqual(res.deductible_half, 14_786.69)

    def test_hand_worked_2026_below_cap(self):
        # Net $100,000 -> Line 4a $92,350 -> SS $11,451.40 + Med $2,678.15 = $14,129.55
        res = compute_schedule_se(100_000.0, w2_ss_wages=0.0, year=2026)
        self.assertEqual(res.se_taxable_earnings, 92_350.00)
        self.assertEqual(res.social_security_tax, 11_451.40)
        self.assertEqual(res.medicare_tax, 2_678.15)
        self.assertEqual(res.total_se_tax, 14_129.55)

    def test_under_400_threshold_zero_tax(self):
        # IRC 1402(b)(2): SE net earnings ($430 * 0.9235 = $397.105) < $400 -> $0 SE tax
        res = compute_schedule_se(430.0, year=2026)
        self.assertEqual(res.total_se_tax, 0.0)

    def test_w2_reduces_ss_cap(self):
        # W-2 $150,000 leaves $34,500 of 2026 SSA cap ($34,500 * 0.124 = $4,278.00)
        res = compute_schedule_se(100_000.0, w2_ss_wages=150_000.0, year=2026)
        self.assertEqual(res.remaining_ss_cap, 34_500.00)
        self.assertEqual(res.social_security_tax, 4_278.00)
        self.assertEqual(res.medicare_tax, 2_678.15)
        self.assertEqual(res.total_se_tax, 6_956.15)

    def test_se100_dataset_structure_and_ground_truth(self):
        p = REPO / "dataset" / "se_freelancer_100.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rows), 100)
        counts = {"below_cap": 0, "near_cap": 0, "above_cap": 0}
        for r in rows:
            counts[r["group"]] += 1
            res = compute_schedule_se(r["inputs"]["net_profit_usd"], year=2026)
            self.assertAlmostEqual(r["expected"], res.total_se_tax, places=2)
        self.assertEqual(counts, {"below_cap": 40, "near_cap": 20, "above_cap": 40})


class TestEvaluateScorer(unittest.TestCase):
    def test_parse_final_and_boxed_and_think(self):
        self.assertEqual(evaluate.parse_answer("Steps...\nFINAL: $14,129.55"), (14129.55, "final"))
        self.assertEqual(evaluate.parse_answer("<think>FINAL: 999</think>\nFINAL: **$14,129.55**"), (14129.55, "final"))
        self.assertEqual(evaluate.parse_answer(r"\[\boxed{26,\!499.26}\]"), (26499.26, "boxed"))
        self.assertEqual(evaluate.parse_answer("No marker just 14129.55 in prose"), (None, "none"))

    def test_cutoff_never_scored_as_wrong_or_exact(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "ds.jsonl"
            pr = Path(td) / "pr.jsonl"
            ds.write_text(json.dumps({"id": "T-1", "category": "us_2026_se_tax", "expected": 100.0, "tolerance_abs": 1.0}) + "\n")
            # Even if a truncated response accidentally contains FINAL: 50, cut_off=True MUST count as truncated only!
            pr.write_text(json.dumps({"id": "T-1", "output": "FINAL: 50", "output_tokens": 2048, "cut_off": True}) + "\n")
            res = evaluate.score(ds, pr, quiet=True)
            self.assertEqual(res["truncated"], 1)
            self.assertEqual(res["wrong"], 0)
            self.assertEqual(res["exact"], 0)

    def test_by_group_and_thought_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "ds.jsonl"
            pr = Path(td) / "pr.jsonl"
            ds_rows = [
                {"id": "G-1", "category": "us_2026_se_tax", "group": "below_cap", "expected": 100.0, "tolerance_abs": 1.0},
                {"id": "G-2", "category": "us_2026_se_tax", "group": "above_cap", "expected": 200.0, "tolerance_abs": 1.0},
            ]
            pr_rows = [
                {"id": "G-1", "output": "FINAL: 100.00", "output_tokens": 50, "candidates_tokens": 10, "thoughts_tokens": 40, "cut_off": False},
                {"id": "G-2", "output": "FINAL: 250.00", "output_tokens": 70, "candidates_tokens": 20, "thoughts_tokens": 50, "cut_off": False},
            ]
            ds.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n")
            pr.write_text("\n".join(json.dumps(r) for r in pr_rows) + "\n")
            res = evaluate.score(ds, pr, quiet=True)
            self.assertEqual(res["avg_candidates_tokens"], 15.0)
            self.assertEqual(res["avg_thoughts_tokens"], 45.0)
            self.assertEqual(res["by_group"]["below_cap"]["exact"], 1)
            self.assertEqual(res["by_group"]["above_cap"]["wrong"], 1)
            self.assertEqual(res["by_group"]["above_cap"]["median_abs_error"], 50.0)


if __name__ == "__main__":
    unittest.main()
