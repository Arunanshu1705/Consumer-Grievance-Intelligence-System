import pandas as pd

from app.streamlit_app import (
    daily_complaint_counts,
    filter_reporting_period,
    overview_category_counts,
    build_overview_metrics,
    overview_kpis,
    recent_activity,
)


def sample_frame():
    return pd.DataFrame({
        "complaint_id": ["a", "b", "c", "d", "e", "f"],
        "complaint_date": ["2025-12-01", "2025-12-02", "2025-12-02", "2025-12-04", None, "bad-date"],
        "complaint_time": ["08:00:00", "09:00:00", "10:00:00", "11:00:00", "12:00:00", "12:00:00"],
        "completion_by_date": ["2025-12-01", "2025-12-02", "2025-12-03", "2025-12-03", None, None],
        "completion_time": ["09:00:00", "09:00:00", "10:00:00", "10:00:00", None, None],
        "complaint_type": ["No Power Supply-Individual", "No Power Supply-Area", "Emergency", None, " ", "Unknown"],
        "section_name": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "source": ["Call", "Web", "Call", "IVRS", "Web", "Call"],
        "office_that_resolved_it": ["Office A", None, "Office B", "", "Office A", None],
    })


def test_date_filter_is_inclusive_and_drops_invalid_dates():
    filtered = filter_reporting_period(sample_frame(), "2025-12-02", "2025-12-02")
    assert filtered.complaint_id.tolist() == ["b", "c"]
    assert filter_reporting_period(sample_frame(), "2025-12-10", "2025-12-11").empty


def test_unfiltered_data_keeps_invalid_date_rows_but_filtered_range_does_not():
    assert len(filter_reporting_period(sample_frame())) == 6
    assert len(filter_reporting_period(sample_frame(), "2025-12-01", "2025-12-04")) == 4


def test_category_and_kpi_reconciliation_and_actual_resolution_cleaning():
    frame = filter_reporting_period(sample_frame(), "2025-12-01", "2025-12-04")
    categories = overview_category_counts(frame)
    kpis = overview_kpis(frame)
    assert categories.sum() == kpis["total"] == 4
    assert kpis["no_power_supply"] == categories["No Power Supply-Individual"] + categories["No Power Supply-Area"] == 2
    assert kpis["emergency"] == categories["Emergency"] == 1
    # Valid durations are 1h, 0h and 23h; negative and missing durations are excluded.
    assert kpis["average_resolution"] == (1.0 + 0.0 + 24.0) / 3


def test_daily_trend_is_chronological_and_fills_zero_days():
    frame = filter_reporting_period(sample_frame(), "2025-12-01", "2025-12-04")
    trend = daily_complaint_counts(frame, "2025-12-01", "2025-12-04")
    assert trend.Date.tolist() == list(pd.date_range("2025-12-01", "2025-12-04"))
    assert trend.Complaints.tolist() == [1, 2, 0, 1]


def test_recent_activity_uses_filtered_frame_and_newest_first():
    frame = filter_reporting_period(sample_frame(), "2025-12-02", "2025-12-04")
    recent = recent_activity(frame, limit=10)
    assert recent["Complaint ID"].tolist() == ["d", "c", "b"]
    assert recent.iloc[0]["Complaint date"] == "04 Dec 2025"


def test_missing_date_column_is_empty_when_period_requested():
    assert filter_reporting_period(pd.DataFrame({"complaint_id": ["a"]}), "2025-01-01", "2025-01-02").empty


def test_all_overview_reconciliation_invariants():
    frame=filter_reporting_period(sample_frame(),"2025-12-01","2025-12-04")
    result=build_overview_metrics(frame)
    assert result["total"]==len(frame)
    assert result["category_counts"].sum()==result["total"]
    assert result["no_power_supply"]==result["category_counts"].get("No Power Supply-Individual",0)+result["category_counts"].get("No Power Supply-Area",0)
    assert result["emergency"]==result["category_counts"].get("Emergency",0)
    assert result["office_counts"].sum()==result["total"]
    assert result["source_counts"].sum()==result["total"]
    assert result["daily_counts"].Complaints.sum()==result["total"]
    assert set(result["recent_activity"]["Complaint ID"]).issubset(set(frame.complaint_id))
