"""Unit tests for outage-cluster detection (Phase 4)."""

from __future__ import annotations

import pandas as pd

from src.outage_detection import OutageConfig, detect_outage_clusters


class TestOutageDetectionPhase4:
    def test_burst_vs_high_baseline(self):
        rows = []
        start = pd.Timestamp("2025-11-01 00:00:00")
        for w in range(5):
            t = start + pd.Timedelta(weeks=w)
            n_burst = 2 if w < 4 else 20
            for i in range(n_burst):
                rows.append({
                    "complaint_date": t.strftime("%Y-%m-%d"),
                    "complaint_time": f"10:{i % 60:02d}:00",
                    "section_name": "BURST_SEC",
                    "sub_division_name": "SD1",
                    "division_name": "D1",
                    "complaint_type": "No Power Supply-Area",
                    "complaint_sub_type": "No Power Supply",
                })
            for i in range(20):
                rows.append({
                    "complaint_date": t.strftime("%Y-%m-%d"),
                    "complaint_time": f"14:{i % 60:02d}:00",
                    "section_name": "HIGH_BASE_SEC",
                    "sub_division_name": "SD1",
                    "division_name": "D1",
                    "complaint_type": "No Power Supply-Area",
                    "complaint_sub_type": "No Power Supply",
                })
        df = pd.DataFrame(rows)
        cfg = OutageConfig(
            geo_level="section_name",
            min_count=8,
            z_threshold=3.0,
            mad_threshold=3.0,
            rule_count_threshold=15,
        )
        alerts = detect_outage_clusters(df, cfg=cfg)
        burst = alerts[alerts["geo_value"] == "BURST_SEC"]
        high = alerts[alerts["geo_value"] == "HIGH_BASE_SEC"]
        assert ((burst["z_score_hit"]) | (burst["mad_hit"])).any()
        assert not high["z_score_hit"].any()
        assert not high["mad_hit"].any()
