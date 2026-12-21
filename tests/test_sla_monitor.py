"""Unit tests for SLA monitoring engine (Phase 4)."""

from __future__ import annotations

import pandas as pd

from src import sla_monitor


class TestSlaEnginePhase4:
    def test_rules_parsed_and_no_headers(self):
        rules = sla_monitor.parse_response_time_rules()
        assert len(rules) == 14
        assert set(rules["period_unit"].unique()) <= {"hours", "calendar_days", "working_days"}
        assert not rules["period_text"].str.contains("Response Time", case=False, na=False).any()

    def test_deadlines_hours_and_working_days(self):
        t_mon = pd.Timestamp("2025-12-01 10:00:00")  # Monday
        dl_6h = sla_monitor.rule_deadline(t_mon, {"period_value": 6.0, "period_unit": "hours"})
        dl_24h = sla_monitor.rule_deadline(t_mon, {"period_value": 24.0, "period_unit": "hours"})
        dl_30wd = sla_monitor.rule_deadline(t_mon, {"period_value": 30.0, "period_unit": "working_days"})

        assert dl_6h == pd.Timestamp("2025-12-01 16:00:00")
        assert dl_24h == pd.Timestamp("2025-12-02 10:00:00")
        # 30 working days (Mon-Sat, skipping 5 Sundays) = 35 calendar days -> 2026-01-05
        assert dl_30wd == pd.Timestamp("2026-01-05 10:00:00")

    def test_sla_status_classifications(self):
        t0 = pd.Timestamp("2025-12-01 10:00:00")
        dl = pd.Timestamp("2025-12-01 16:00:00")
        df = pd.DataFrame({
            "registered_at": [t0, t0, t0, t0],
            "completed_at": [
                pd.Timestamp("2025-12-01 14:00:00"),
                pd.Timestamp("2025-12-01 18:00:00"),
                pd.NaT,
                pd.NaT,
            ],
            "sla_deadline_at": [dl, dl, dl, pd.NaT],
            "sla_strictest_deadline_at": [dl, dl, dl, pd.NaT],
        })
        statuses = sla_monitor.classify_sla_status(df, now=pd.Timestamp("2025-12-01 18:00:00")).tolist()
        assert statuses == [
            "resolved_within_sla",
            "resolved_after_sla",
            "overdue",
            "no_applicable_rule",
        ]
