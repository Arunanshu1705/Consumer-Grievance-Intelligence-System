"""Phase 3 unit tests — runnable without pytest:

    python -m unittest tests.test_phase3 -v
    # or
    python tests/test_phase3.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import sla_monitor  # noqa: E402
from src.metrics_lite import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    recall_score,
    roc_auc_score,
)


class TestMetricsLite(unittest.TestCase):
    def test_perfect_scores(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(average_precision_score(y, p), 1.0)
        self.assertAlmostEqual(roc_auc_score(y, p), 1.0)

    def test_inverted_scores(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        p = np.array([0.5, 0.4, 0.6, 0.3, 0.7, 0.2])
        self.assertAlmostEqual(roc_auc_score(y, p), 0.0)

    def test_multiclass_f1_and_cm(self):
        yt = np.array(["a", "b", "a", "c"])
        yp = np.array(["a", "a", "b", "c"])
        self.assertAlmostEqual(accuracy_score(yt, yp), 0.5)
        cm = confusion_matrix(yt, yp, labels=["a", "b", "c"])
        self.assertEqual(cm.tolist(), [[1, 1, 0], [1, 0, 0], [0, 0, 1]])
        # class a: p=0.5 r=0.5 f1=0.5 ; b: p=0 r=0 f1=0 ; c: 1,1,1 -> macro=0.5
        self.assertAlmostEqual(f1_score(yt, yp, labels=["a", "b", "c"], average="macro"), 0.5)

    def test_regression_metrics(self):
        yt = np.array([1.0, 2.0, 3.0])
        yp = np.array([1.5, 2.0, 2.0])
        self.assertAlmostEqual(mean_absolute_error(yt, yp), (0.5 + 0 + 1.0) / 3)
        self.assertGreater(r2_score(yt, yp), 0.0)


class TestSlaMonitor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = sla_monitor.parse_response_time_rules()

    def test_rule_count(self):
        # 14 leaf rules parsed from the 23-row source table
        self.assertEqual(len(self.rules), 14)
        self.assertTrue((self.rules["period_unit"].isin(["hours", "calendar_days", "working_days"])).all())

    def test_applicability_no_false_city(self):
        # 'electricity' must NOT trigger urban applicability (regression test)
        row = self.rules[self.rules["description_of_complaint"].str.contains("electricity bills")].iloc[0]
        self.assertEqual(row["applicability"], "both")

    def test_supply_candidates_urban_vs_rural(self):
        urban = sla_monitor.resolve_sla_candidates(
            self.rules, sub_type="No Power Supply-Individual", segment="URBAN"
        )
        rural = sla_monitor.resolve_sla_candidates(
            self.rules, sub_type="No Power Supply-Area", segment="RURAL"
        )
        self.assertEqual(urban["status"], "ambiguous")
        self.assertTrue(all(c["applicability"] in ("urban", "both") for c in urban["candidates"]))
        self.assertTrue(all(c["applicability"] in ("rural", "both") for c in rural["candidates"]))

    def test_voltage_selector_uses_category(self):
        lt = sla_monitor.resolve_sla_candidates(
            self.rules, sub_type="Low Voltage", segment="RURAL", category="LT_GENPRPS"
        )
        ht = sla_monitor.resolve_sla_candidates(
            self.rules, sub_type="High Voltage", segment="URBAN", category="HT_IND_M"
        )
        self.assertEqual([c["rule_id"] for c in lt["candidates"]], ["R10"])  # 120 days
        self.assertEqual([c["rule_id"] for c in ht["candidates"]], ["R11"])  # 180 days
        self.assertTrue(lt["unresolved_alternatives"])  # 15-day conditional rule preserved

    def test_emergency_unmatched(self):
        res = sla_monitor.resolve_sla_candidates(
            self.rules, sub_type="Fire/Accident/Hospital Electricity Issue", segment="URBAN"
        )
        self.assertEqual(res["status"], "unmatched")
        self.assertEqual(res["candidates"], [])

    def test_rule_deadline_units(self):
        reg = pd.Timestamp("2025-06-02 10:00:00")  # Monday
        hrs = sla_monitor.rule_deadline(reg, {"period_value": 6, "period_unit": "hours"})
        self.assertEqual(hrs, reg + pd.Timedelta(hours=6))
        days = sla_monitor.rule_deadline(reg, {"period_value": 15, "period_unit": "calendar_days"})
        self.assertEqual(days, reg + pd.Timedelta(days=15))
        wd = sla_monitor.rule_deadline(reg, {"period_value": 30, "period_unit": "working_days"})
        # 30 working days (Mon-Sat) from Mon 2025-06-02 -> skips Sundays
        self.assertEqual(wd.dayofweek, reg.dayofweek)
        self.assertGreater((wd - reg).days, 30)  # Sundays excluded -> >30 calendar days

    def test_classify_sla_status(self):
        reg = pd.Timestamp("2025-06-02 10:00:00")
        sla_df = pd.DataFrame(
            {
                "registered_at": [reg, reg, reg, reg],
                "completed_at": [reg + pd.Timedelta(hours=2), reg + pd.Timedelta(days=40), pd.NaT, pd.NaT],
                "sla_deadline_at": [reg + pd.Timedelta(hours=6)] * 4,
                "sla_strictest_deadline_at": [reg + pd.Timedelta(hours=6)] * 4,
            }
        )
        now = reg + pd.Timedelta(hours=8)
        status = sla_monitor.classify_sla_status(sla_df, now=now)
        self.assertEqual(status.tolist(), ["resolved_within_sla", "resolved_after_sla", "overdue", "overdue"])


class TestPastVolumeEquivalence(unittest.TestCase):
    """Verify PastVolumeIndex matches _compute_past_window_counts semantics."""

    def test_strictly_past_counts(self):
        from src.feature_engineering import _compute_past_window_counts
        from src.inference import PastVolumeIndex

        rng = np.random.RandomState(0)
        n = 500
        ts = np.sort(rng.randint(1_700_000_000, 1_700_100_000, size=n))
        keys = rng.choice(["A", "B", "C"], size=n)

        # Reference implementation
        codes = pd.Categorical(keys).codes
        ref, _ = _compute_past_window_counts(ts, codes, windows_seconds=[3600])

        # Index implementation (needs all key columns the index tracks)
        feat = pd.DataFrame(
            {
                "geo_section_key": keys,
                "geo_subdiv_key": keys,
                "division_name": keys,
                "source": keys,
            }
        )
        idx = PastVolumeIndex(feat, ts)
        got = idx.transform(feat.copy(), ts)
        # transform counts all five key types; section map corresponds to geo_section_key
        np.testing.assert_allclose(got["prev_1h_section"].to_numpy(), ref[3600], rtol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
