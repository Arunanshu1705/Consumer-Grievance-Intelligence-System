"""Integration, leakage, and dashboard smoke tests for inference pipeline (Phase 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import inference
from src.config import FORBIDDEN_FEATURE_COLUMNS, MODELS_DIR
from src.feature_engineering import build_intake_features_v2


def _test_batch() -> pd.DataFrame:
    return pd.DataFrame([
        # 1. Normal complaint
        {
            "source": "IVR",
            "complaint_date": "2025-12-10",
            "complaint_time": "10:15:00",
            "circle_name": "KHURDA",
            "division_name": "BED",
            "sub_division_name": "BEG",
            "section_name": "BEG",
            "segment_rural_urban": "RURAL",
            "category": "Domestic",
        },
        # 2. Emergency-like intake record (late night, toll-free/IVR)
        {
            "source": "Toll Free",
            "complaint_date": "2025-12-10",
            "complaint_time": "23:45:00",
            "circle_name": "CUTTACK",
            "division_name": "CED",
            "sub_division_name": "CES",
            "section_name": "CES",
            "segment_rural_urban": "URBAN",
            "category": "Domestic",
        },
        # 3. Missing optional values
        {
            "source": None,
            "complaint_date": "2025-12-10",
            "complaint_time": "14:00:00",
            "circle_name": "",
            "division_name": None,
            "sub_division_name": None,
            "section_name": "SEC_UNKNOWN",
            "segment_rural_urban": None,
            "category": None,
        },
        # 4 & 5. Identical timestamps in different sections
        {
            "source": "Web",
            "complaint_date": "2025-12-10",
            "complaint_time": "14:00:00",
            "circle_name": "KHURDA",
            "division_name": "BED",
            "sub_division_name": "BEG",
            "section_name": "SEC_A",
            "segment_rural_urban": "URBAN",
            "category": "Commercial",
        },
        {
            "source": "Web",
            "complaint_date": "2025-12-10",
            "complaint_time": "14:00:00",
            "circle_name": "KHURDA",
            "division_name": "BED",
            "sub_division_name": "BEG",
            "section_name": "SEC_B",
            "segment_rural_urban": "URBAN",
            "category": "Commercial",
        },
        # 6. Timestamp earlier than all historical records
        {
            "source": "IVR",
            "complaint_date": "2020-01-01",
            "complaint_time": "00:00:00",
            "circle_name": "KHURDA",
            "division_name": "BED",
            "sub_division_name": "BEG",
            "section_name": "BEG",
            "segment_rural_urban": "RURAL",
            "category": "Domestic",
        },
    ])


class TestInferenceConsistencyPhase4:
    def test_feature_schema_and_no_leakage(self):
        assets = inference.ensure_inference_assets()
        cols = assets["feature_columns"]
        assert not [c for c in cols if c in FORBIDDEN_FEATURE_COLUMNS]

        batch = _test_batch()
        idx = inference.PastVolumeIndex.build(
            build_intake_features_v2(batch.iloc[:1]), batch.iloc[:1]
        )
        X = inference.build_v3_features_for(batch, idx)
        assert list(X.columns) == cols

        cb, gb = inference._prepare_frames(X, assets)
        assert list(cb.columns) == cols
        assert list(gb.columns) == cols
        for c in assets["num_cols"]:
            assert np.issubdtype(cb[c].dtype, np.floating)
            assert np.issubdtype(gb[c].dtype, np.floating)
        for c in assets["cat_cols"]:
            assert isinstance(gb[c].dtype, pd.CategoricalDtype)

    def test_all_prediction_helpers_on_edge_batch(self):
        if not (MODELS_DIR / "best_complaint_classifier.joblib").exists():
            pytest.skip("Model bundles not present")

        assets = inference.ensure_inference_assets()
        batch = _test_batch()
        idx = inference.PastVolumeIndex.build(
            build_intake_features_v2(batch.iloc[:1]), batch.iloc[:1]
        )
        X = inference.build_v3_features_for(batch, idx)

        c_probs, c_labels = inference.predict_complaint_type(X, assets=assets)
        assert c_probs.shape == (len(batch), len(c_labels))
        assert np.all(np.isfinite(c_probs))
        assert np.all((c_probs >= 0.0) & (c_probs <= 1.0))
        np.testing.assert_allclose(c_probs.sum(axis=1), 1.0, atol=1e-5)

        o_probs, o_labels = inference.predict_office(X, assets=assets)
        assert o_probs.shape == (len(batch), len(o_labels))
        assert np.all(np.isfinite(o_probs))
        assert np.all((o_probs >= 0.0) & (o_probs <= 1.0))
        np.testing.assert_allclose(o_probs.sum(axis=1), 1.0, atol=1e-5)

        e_probs, e_th = inference.predict_emergency(X, assets=assets)
        assert e_probs.shape == (len(batch),)
        assert np.all(np.isfinite(e_probs))
        assert np.all((e_probs >= 0.0) & (e_probs <= 1.0))
        assert 0.0 < e_th < 1.0

        r_hours = inference.predict_resolution_hours(batch, assets=assets, index=idx)
        assert r_hours.shape == (len(batch),)
        assert np.all(np.isfinite(r_hours))
        assert np.all(r_hours >= 0.0)

        out = inference.run_all_predictions(batch, index=idx)
        assert out["n"] == len(batch)
        assert len(out["complaint_type"]) == len(batch)
        assert len(out["office"]) == len(batch)
        assert len(out["emergency_flag"]) == len(batch)
        assert len(out["resolution_hours_pred"]) == len(batch)
        assert "sla" in out

    def test_dashboard_module_imports_and_compiles(self):
        import py_compile

        py_compile.compile("app/streamlit_app.py", doraise=True)
