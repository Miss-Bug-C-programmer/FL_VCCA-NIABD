"""Small analytic fixtures for matched, seed-level summaries."""

import csv
import math
from pathlib import Path
import tempfile
import unittest

from purify_stats import summarize


class TestPurifyStats(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.opts = dict(attacks=["a", "b"], seeds=[2, 10, 20], rounds=[50, 80],
                         methods=["other", "FedKIND"], outdir=Path(directory.name))

    def rows(self):
        rows = []
        for attack in self.opts["attacks"]:
            for seed, diff in zip(self.opts["seeds"], (0.1, 0.2, 0.3)):
                for r in self.opts["rounds"]:
                    for method in self.opts["methods"]:
                        gap = diff if attack == "a" else -diff
                        if r != 50:
                            gap = 0.0
                        rows.append(dict(
                            attack=attack, seed=seed, round=r, method=method,
                            ta=0.8 if method == "other" else 0.79,
                            aa=0.4 + gap if method == "other" else 0.4,
                            ta_n=100, aa_n=90, plan_id=f"{attack}-{seed}",
                        ))
        return rows

    def read(self, name):
        with (self.opts["outdir"] / f"{name}.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_pairs_signed_and_macro_averaged_within_seed(self):
        paths = summarize(self.rows(), **self.opts)
        self.assertEqual(set(paths), {"paired_by_seed", "paired_summary", "method_summary"})
        summaries = {(r["attack"], r["period"]): r for r in self.read("paired_summary")}
        first = summaries["a", "R50"]
        self.assertEqual(float(first["delta_aa_mean_pp"]), 20)
        self.assertEqual(float(first["delta_aa_sd_pp"]), 10)
        self.assertEqual(float(first["delta_ta_mean_pp"]), -1)
        self.assertEqual(first["verdict"], "lower_aa_ta_within_margin")
        self.assertEqual(float(first["aa_sign_p_two_sided"]), 0.25)
        self.assertEqual(summaries["b", "R50"]["verdict"], "higher_aa")
        self.assertEqual(float(summaries["b", "R50"]["delta_aa_mean_pp"]), -20)
        macro = summaries["MACRO", "R50"]
        self.assertEqual(macro["n_seeds"], "3")
        self.assertEqual(macro["aa_ties"], "3")
        self.assertEqual(macro["aa_sign_p_two_sided"], "")
        self.assertEqual(float(macro["delta_aa_sd_pp"]), 0)
        self.assertEqual(len(self.read("paired_by_seed")), 18)
        self.assertEqual(len(self.read("method_summary")), 12)
        summarize(self.rows(), **self.opts, ta_margin_pp=0.5)
        self.assertEqual(self.read("paired_summary")[0]["verdict"], "lower_aa_ta_below_margin")

    def test_snapshot_window_separate_from_endpoint_and_sd(self):
        self.opts["rounds"] = [*range(21, 51), 80]
        summarize(self.rows(), **self.opts)
        a = {row["period"]: row for row in self.read("paired_summary") if row["attack"] == "a"}
        self.assertEqual(set(a), {"R21-50", "R50", "R80"})
        self.assertAlmostEqual(float(a["R21-50"]["delta_aa_mean_pp"]), 20 / 30)
        self.assertAlmostEqual(float(a["R21-50"]["delta_aa_sd_pp"]), 10 / 30)
        self.assertEqual(float(a["R50"]["delta_aa_mean_pp"]), 20)
        self.assertEqual(float(a["R80"]["delta_aa_mean_pp"]), 0)

    def test_smoke_single_seed_no_sd(self):
        self.opts.update(seeds=[2], rounds=[2])
        summarize(self.rows(), **self.opts)
        self.assertEqual(self.read("paired_summary")[0]["period"], "R2")
        self.assertEqual(self.read("method_summary")[0]["ta_sd_pct"], "")

    def test_reject_incomplete_duplicate_unmatched_or_invalid(self):
        valid = self.rows()
        invalid = [valid[:-1], valid + [valid[0]]]
        for patch in (dict(aa_n=89), dict(plan_id="other"), dict(ta_n=0),
                      dict(ta=math.nan), dict(aa=math.inf), dict(aa=-1), dict(seed=4)):
            invalid.append([dict(valid[0], **patch), *valid[1:]])
        for rows in invalid:
            with self.assertRaises(ValueError):
                summarize(rows, **self.opts)
        self.assertFalse(list(self.opts["outdir"].iterdir()))


if __name__ == "__main__":
    unittest.main()
