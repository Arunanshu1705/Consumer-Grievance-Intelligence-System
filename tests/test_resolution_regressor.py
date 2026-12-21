"""Unit tests for resolution-time target construction & non-negativity (Phase 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.resolution_regressor import derive_resolution_frame


class TestResolutionRegressorPhase4:
    def test_excludes_negative_and_missing_durations(self):
        df = pd.DataFrame({
            "complaint_date": ["2025-12-01", "2025-12-01", "2025-12-01", "2025-12-01"],
            "complaint_time": ["10:00:00", "10:00:00", "10:00:00", None],
            "completion_by_date": ["2025-12-01", "2025-12-01", "2025-12-01", "2025-12-01"],
            "completion_time": ["12:00:00", "09:00:00", "10:00:00", "12:00:00"],
        })
        clean, audit = derive_resolution_frame(df, "unit_test")
        assert audit["negative_resolution_hours_dropped"] == 1
        assert audit["missing_resolution_hours"] == 1
        assert audit["rows_used"] == 2
        assert np.all(clean["resolution_hours"].to_numpy() >= 0.0)
        assert clean["resolution_hours"].iloc[0] == 2.0
        assert clean["resolution_hours"].iloc[1] == 0.0
