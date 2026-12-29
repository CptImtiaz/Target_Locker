"""Metrics and statistics against hand-computed values."""
import unittest

import numpy as np

from target_locker.metrics import (aggregate, auroc, ece, evaluate_sequence, iou_xywh,
                                   risk_coverage)
from target_locker.stats import (bootstrap_ci, compare_to_reference, friedman_nemenyi, holm, paired_test)


def track(n=200):
    gt = np.tile([50.0, 50.0, 20.0, 30.0], (n, 1))
    gt[:, 0] += np.arange(n)
    return gt


class TestMetrics(unittest.TestCase):
    def test_iou(self):
        a = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [np.nan] * 4])
        b = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [0, 0, 10, 10]])
        np.testing.assert_allclose(iou_xywh(a, b), [1.0, 1 / 3, 0.0])

    def test_perfect_and_empty_tracker(self):
        gt = track()
        absent = np.zeros(len(gt), bool)
        perfect = evaluate_sequence(gt, absent, gt.copy())
        self.assertAlmostEqual(perfect["auc"], 20 / 21, places=6)      # overlap 1 > every threshold except t=1
        self.assertEqual(perfect["precision"], 1.0)
        empty = gt.copy(); empty[1:] = np.nan
        none = evaluate_sequence(gt, absent, empty)
        self.assertEqual(none["auc"], 0.0)
        self.assertEqual(none["precision"], 0.0)

    def test_long_term_rewards_abstention_in_absence(self):
        gt = track()
        absent = np.zeros(len(gt), bool); absent[80:140] = True
        honest = gt.copy(); honest[absent] = np.nan                   # reports 'absent' correctly
        liar = gt.copy(); liar[absent] = [5, 5, 20, 30]               # confident box on background
        a = aggregate({"s": evaluate_sequence(gt, absent, honest)})
        b = aggregate({"s": evaluate_sequence(gt, absent, liar)})
        self.assertGreater(a["lt_f"], b["lt_f"])
        self.assertEqual(a["absent_fp_rate"], 0.0)
        self.assertEqual(b["absent_fp_rate"], 1.0)
        self.assertGreater(b["confident_wrong_runs_per_1k"], 0)

    def test_reacquisition_events_and_delay(self):
        gt = track(300)
        absent = np.zeros(300, bool); absent[100:220] = True          # 120-frame absence
        pred = gt.copy(); pred[100:230] = np.nan                       # relocks 10 frames after reappearance
        r = evaluate_sequence(gt, absent, pred, fps=30)
        self.assertEqual(r["n_reacq_events"], 1)
        self.assertEqual(r["reacq_success"], 1.0)
        self.assertEqual(r["reacq_delay"], 10)
        self.assertEqual(r["n_long_events"], 1)
        never = gt.copy(); never[100:] = np.nan
        self.assertEqual(evaluate_sequence(gt, absent, never, fps=30)["reacq_success"], 0.0)

    def test_wrong_reacquisition_from_states(self):
        gt = track(100)
        absent = np.zeros(100, bool)
        pred = gt.copy(); pred[60] = [400, 400, 20, 30]
        state = "L" * 50 + "S" * 10 + "R" + "L" * 39
        r = evaluate_sequence(gt, absent, pred, state=state)
        self.assertEqual(r["n_reacquisitions"], 1)
        self.assertEqual(r["wrong_reacquisitions"], 1)
        self.assertEqual(r["n_loss_events"], 1)

    def test_calibration_metrics(self):
        self.assertAlmostEqual(ece([0.8] * 10, [1] * 8 + [0] * 2), 0.0)
        self.assertAlmostEqual(ece([1.0] * 4, [0] * 4), 1.0)
        self.assertEqual(auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]), 1.0)
        self.assertEqual(auroc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]), 0.0)
        cov, risk, aurc = risk_coverage([0.9, 0.8, 0.3, 0.2], [1, 1, 0, 0])
        np.testing.assert_allclose(risk, [0, 0, 1 / 3, 0.5])
        self.assertAlmostEqual(aurc, (0 + 0 + 1 / 3 + 0.5) / 4)

    def test_search_items_labelled_from_gt(self):
        gt = track(50)
        x, y, w, h = gt[20]
        searches = [{"frame": 20, "accepted": True, "candidates": [{"bbox": [x, y, x + w, y + h], "rank": 0.9}]},
                    {"frame": 30, "accepted": False, "candidates": [{"bbox": [0, 0, 5, 5], "rank": 0.2}]}]
        r = evaluate_sequence(gt, np.zeros(50, bool), gt.copy(), searches=searches)
        self.assertEqual(r["search_items"], [(0.9, 1, True), (0.2, 0, False)])


class TestStats(unittest.TestCase):
    def test_paired_wilcoxon(self):
        rng = np.random.default_rng(0)
        b = rng.random(60)
        a = b + 0.05 + rng.normal(0, 0.02, 60)
        r = paired_test(a, b)
        self.assertLess(r["p"], 1e-6)
        self.assertGreater(r["rank_biserial"], 0.9)
        self.assertGreater(r["ci95_diff"][0], 0)
        self.assertEqual(r["wins"] + r["ties"] + r["losses"], 60)
        same = paired_test(b, b)
        self.assertEqual(same["p"], 1.0)
        lower_better = paired_test(b - 0.1, b, higher_is_better=False)
        self.assertGreater(lower_better["wins"], 50)

    def test_holm(self):
        adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)                         # monotone

    def test_friedman_nemenyi(self):
        rng = np.random.default_rng(1)
        base = rng.random(40)
        fr = friedman_nemenyi({"best": base + 0.2, "mid": base + 0.1, "worst": base})
        self.assertLess(fr["p"], 1e-6)
        self.assertEqual(min(fr["avg_ranks"], key=fr["avg_ranks"].get), "best")
        self.assertAlmostEqual(fr["cd"], 2.343 * np.sqrt(3 * 4 / (6 * 40)), places=6)

    def test_bootstrap_and_reference(self):
        lo, hi = bootstrap_ci(np.arange(100.0))
        self.assertLess(lo, 49.5); self.assertGreater(hi, 49.5)
        rng = np.random.default_rng(2)
        x = rng.random(30)
        comp = compare_to_reference({"ours": x + 0.1, "a": x, "b": x + 0.09}, "ours")
        self.assertIn("p_holm", comp["a"])
        self.assertLess(comp["a"]["p_holm"], 0.05)


if __name__ == "__main__":
    unittest.main()
