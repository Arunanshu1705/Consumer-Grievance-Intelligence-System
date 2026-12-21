"""Unit & leakage tests for causal past-volume features (Phase 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FORBIDDEN_FEATURE_COLUMNS
from src.feature_engineering import (
    add_causal_past_volume_features,
    build_intake_features_v2,
)
from src.inference import PastVolumeIndex, build_v3_features_for


def _make_sample(rows: list[dict]) -> pd.DataFrame:
    base = {
        "source": "IVR",
        "circle_name": "C1",
        "division_name": "D1",
        "sub_division_name": "SD1",
        "section_name": "SEC1",
        "segment_rural_urban": "URBAN",
        "category": "Domestic",
    }
    return pd.DataFrame([{**base, **r} for r in rows])


class TestCausalPastVolumeFeatures:
    def test_true_1h_window_and_strict_past(self):
        df = _make_sample([
            {"complaint_date": "2025-12-01", "complaint_time": "10:00:00"},
            {"complaint_date": "2025-12-01", "complaint_time": "10:30:00"},
            {"complaint_date": "2025-12-01", "complaint_time": "10:30:00"},  # identical timestamp
            {"complaint_date": "2025-12-01", "complaint_time": "11:00:00"},  # exactly 60m after row 0
            {"complaint_date": "2025-12-01", "complaint_time": "11:00:01"},  # >60m after row 0
        ])
        v2 = build_intake_features_v2(df)
        X, _ = add_causal_past_volume_features(v2, df)

        # Row 0: no prior -> 0
        assert X["prev_1h_section"].iloc[0] == 0.0
        assert X["time_since_prev_section_min"].iloc[0] == -1.0

        # Row 1 & 2 (identical 10:30:00): both see only row 0 (strictly <)
        assert X["prev_1h_section"].iloc[1] == 1.0
        assert X["prev_1h_section"].iloc[2] == 1.0
        assert X["time_since_prev_section_min"].iloc[1] == pytest.approx(30.0)
        assert X["time_since_prev_section_min"].iloc[2] == pytest.approx(30.0)

        # Row 3 (11:00:00): [10:00:00, 11:00:00) includes 10:00:00, 10:30:00, 10:30:00 -> 3
        assert X["prev_1h_section"].iloc[3] == 3.0
        # Row 4 (11:00:01): [10:00:01, 11:00:01) excludes 10:00:00, includes 10:30, 10:30, 11:00 -> 3
        assert X["prev_1h_section"].iloc[4] == 3.0

    def test_train_and_inference_equivalence(self):
        hist = _make_sample([
            {"complaint_date": "2025-12-01", "complaint_time": "09:00:00"},
            {"complaint_date": "2025-12-01", "complaint_time": "09:50:00"},
        ])
        query = _make_sample([
            {"complaint_date": "2025-12-01", "complaint_time": "10:00:00"},
            {"complaint_date": "2025-12-01", "complaint_time": "10:10:00"},
        ])
        hv2 = build_intake_features_v2(hist)
        qv2 = build_intake_features_v2(query)
        _, X_val_batch = add_causal_past_volume_features(hv2, hist, qv2, query)

        idx = PastVolumeIndex.build(hv2, hist)
        X_val_inf = build_v3_features_for(query, idx)

        for col in X_val_batch.columns:
            if pd.api.types.is_numeric_dtype(X_val_batch[col]):
                np.testing.assert_allclose(
                    X_val_batch[col].to_numpy(),
                    X_val_inf[col].to_numpy(),
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_no_forbidden_columns_leak(self):
        df = _make_sample([
            {
                "complaint_date": "2025-12-01",
                "complaint_time": "10:00:00",
                "complaint_type": "Emergency",
                "complaint_sub_type": "Fire",
                "complaint_status": "Closed",
                "completion_by_date": "2025-12-01",
                "completion_time": "11:00:00",
                "office_that_resolved_it": "Section Office",
            }
        ])
        v2 = build_intake_features_v2(df)
        X, _ = add_causal_past_volume_features(v2, df)
        leaked = [c for c in X.columns if c in FORBIDDEN_FEATURE_COLUMNS]
        assert leaked == []
