"""Unit tests for probable duplicate detection (Phase 4)."""

from __future__ import annotations

import pandas as pd

from src.duplicate_detection import DuplicateConfig, detect_probable_duplicates


def _row(cid: str, t: str, sec: str = "SEC1") -> dict:
    return {
        "complaint_id": cid,
        "source": "IVR",
        "circle_name": "C1",
        "division_name": "D1",
        "sub_division_name": "SD1",
        "section_name": sec,
        "segment_rural_urban": "URBAN",
        "category": "Domestic",
        "complaint_date": "2025-12-01",
        "complaint_time": t,
    }


class TestDuplicateDetectionPhase4:
    def test_within_window_and_reproducible(self):
        df = pd.DataFrame([_row("A1", "10:00:00"), _row("A2", "10:08:00")])
        c1, _ = detect_probable_duplicates(df)
        c2, _ = detect_probable_duplicates(df)
        assert len(c1) == 1
        assert c1["confidence"].iloc[0] == c2["confidence"].iloc[0]

    def test_beyond_window_not_clustered(self):
        df = pd.DataFrame([_row("B1", "10:00:00"), _row("B2", "11:15:00")])
        c, _ = detect_probable_duplicates(df, cfg=DuplicateConfig(window_minutes=60.0))
        assert len(c) == 0

    def test_different_sections_not_clustered(self):
        df = pd.DataFrame([_row("C1", "10:00:00", "SEC1"), _row("C2", "10:05:00", "SEC2")])
        c, _ = detect_probable_duplicates(df)
        assert len(c) == 0

    def test_chaining_bounded_by_max_span(self):
        df = pd.DataFrame([
            _row(f"CH{i}", f"{10 + (i * 10) // 60:02d}:{(i * 10) % 60:02d}:00")
            for i in range(10)
        ])
        c, _ = detect_probable_duplicates(df, cfg=DuplicateConfig(window_minutes=60.0))
        assert len(c) >= 2
        assert float(c["timespan_minutes"].max()) <= 60.0
