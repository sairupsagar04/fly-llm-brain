"""Odor lateralisation audit (pre-registered 2027-01-02).

Full MaleCNS run lives in docs/odor-audit-results.json; these
tests pin the protocol machinery on the real extract (pool
counts, deterministic candidate signs) and the gate logic, so a
silent pool/annotation regression cannot rewrite the result.
"""
import unittest

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome
from flybrain.odor_audit import (
    CANDIDATES, pool_counts, select_candidate, trial_scores,
)


class OdorAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = resolve_brain("malecns")
        cls.conn = load_connectome(spec["connections"], spec["neurons"],
                                   source_label=spec["source_label"])

    def test_annotation_classes_preserved(self):
        counts = pool_counts(self.conn)
        self.assertEqual(counts["alpn"], {"left": 169, "right": 190})
        self.assertEqual(counts["alln"], {"left": 109, "right": 118})
        self.assertEqual(counts["mbon"], {"left": 2, "right": 2})
        self.assertEqual(counts["orn"], {"left": 209, "right": 212})

    def test_deterministic_candidate_signs(self):
        scores = trial_scores(self.conn, noise_seed=None, peak=1.0)
        # ORN input control + antennal-lobe pools lateralise
        # one-sided odor; shipped composite + LH do not.
        self.assertTrue(scores["orn"]["paired"])
        self.assertTrue(scores["alpn"]["paired"])
        self.assertTrue(scores["alln"]["paired"])
        self.assertFalse(scores["lh"]["paired"])
        self.assertFalse(scores["composite"]["paired"])
        # Asymmetry that blocks steering adoption is pinned:
        # bilateral failure is documented, magnitude gap is real.
        self.assertLess(scores["alpn"]["odor_left"], -0.1)
        self.assertLess(scores["alpn"]["odor_right"], 0.05)

    def test_selection_excludes_orn_control(self):
        summary = {c: {"paired_rate": 0.0, "mean_lateralisation": 0.0}
                   for c in CANDIDATES}
        summary["orn"] = {"paired_rate": 1.0,
                          "mean_lateralisation": 0.9}
        summary["alpn"] = {"paired_rate": 1.0,
                           "mean_lateralisation": 0.08}
        self.assertEqual(select_candidate(summary), "alpn")


if __name__ == "__main__":
    unittest.main()
