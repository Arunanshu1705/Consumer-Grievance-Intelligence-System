import pandas as pd

from app.streamlit_app import INTAKE_COLUMNS, validate_batch_frame


def valid_frame():
    return pd.DataFrame({
        "source": ["Call Centre"], "complaint_date": ["2026-03-15"], "complaint_time": ["10:30:00"],
        "circle_name": ["Cuttack"], "division_name": ["City"], "sub_division_name": ["Central"],
        "section_name": ["Section 1"], "segment_rural_urban": ["URBAN"], "category": ["DOM_OTH"],
    })


def test_valid_batch_schema_passes_without_changing_columns():
    frame=valid_frame()
    assert set(INTAKE_COLUMNS)==set(frame.columns)
    assert validate_batch_frame(frame)==[]


def test_batch_validation_reports_missing_columns_and_empty_file():
    assert any("Missing required columns" in error for error in validate_batch_frame(pd.DataFrame({"source": ["Call"]})))
    assert validate_batch_frame(pd.DataFrame(columns=INTAKE_COLUMNS))==["The CSV contains no complaint records."]


def test_batch_validation_reports_blank_and_invalid_date_time():
    frame=valid_frame()
    frame.loc[0,"section_name"]=" "
    frame.loc[0,"complaint_date"]="not-a-date"
    frame.loc[0,"complaint_time"]="25:90:00"
    errors=validate_batch_frame(frame)
    assert any("section_name" in error for error in errors)
    assert any("complaint_date" in error for error in errors)
    assert any("complaint_time" in error for error in errors)
