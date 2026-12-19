"""Regression for the two stored synthetic hollow-scan failures."""
import json
from pathlib import Path
import unittest

import numpy as np

from product.adaptive.ranker import AdaptiveRanker
from research.synth_lab import market


class GuardedFallback(unittest.TestCase):
    def test_fallback_keeps_ties_at_cutoff_and_inside_top_five(self):
        path = Path(__file__).resolve().parents[1] / "docs/research/alpha_release_2026-12/guarded/tie_recheck.json"
        cases = json.loads(path.read_text())["failures"]
        self.assertEqual(len(cases), 2)
        for row in cases:
            b = np.array(row["scores"])
            self.assertNotEqual(row["old"], row["expected"])
            out = AdaptiveRanker(["x"]).decide("day", list(map(str, range(len(b)))),
                                               np.zeros((len(b), 1)), b, context={"data_integrity_failed": True})
            self.assertEqual(out["state"], "SAFETY_STOP")
            self.assertEqual(out["influence"], 0.)
            self.assertEqual(out["order"][:5].tolist(), row["expected"])
            np.testing.assert_array_equal(out["order"], np.argsort(-b, kind="stable"))
            np.testing.assert_array_equal(out["order"], np.argsort(-out["final"], kind="stable"))

    def test_retry_streams_are_fixed(self):
        self.assertEqual(set(market.STREAMS), set(market.SCENARIOS))
        self.assertEqual(market.STREAMS["bear"], 2063935010)
        self.assertEqual(market.STREAMS["fake_breakouts"], 1442887491)
