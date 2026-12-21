# GRIDINTEL Overview Refinement — Task 2

## Problems discovered and root causes

- The Overview grouped complaints by month and used string period labels rather than daily calendar timestamps, causing the trend to lose daily detail and use a categorical axis.
- Date filtering was applied in the page body, but no single filtered frame was formally shared by all aggregates; invalid-date handling was implicit.
- No Power Supply and Emergency KPIs used substring matching, which could count labels beyond the exact requested categories.
- Category normalization did not explicitly map missing/blank labels to `Unknown`.
- Resolution duration is not a column in the validation Parquet schema. Actual duration must be derived from registration and completion date/time fields.

## Files changed

- `app/streamlit_app.py`
- `tests/test_overview_aggregation.py`
- `reports/ui_refinement/TASK_2_REPORT.md`

## Implemented corrections

- A shared `filter_reporting_period` returns the single filtered dataframe used for all Overview KPIs, charts and recent activity. Bounds are inclusive at calendar-day granularity. Invalid dates are excluded when a date range is selected and retained in unfiltered mode.
- Category labels are trimmed; missing and blank labels become `Unknown`. No complaint rows are deduplicated.
- The No Power Supply KPI sums exactly `No Power Supply-Individual` and `No Power Supply-Area`. Emergency uses exact `Emergency` category matches.
- Average resolution uses actual elapsed hours from complaint and completion timestamps where present, keeps finite non-negative values only, and returns N/A when none exist. Predicted duration is not used.
- Complaint trend now aggregates by day on a continuous date axis, sorts chronologically and fills zero-complaint days. Tooltips show date and count.
- Office workload and source are horizontal count charts. Recent activity uses only filtered rows, sorts newest date/time first and formats dates for display.
- The reporting period text distinguishes the selected period from full validation data coverage.

## Reconciliation and validation results

- Actual validation schema: 91,685 records; complaint labels include exactly the two No Power Supply categories and `Emergency`; actual resolution source columns are completion date/time and complaint date/time. No `resolution_hours` column is present in the raw validation file.
- Category totals are asserted equal to filtered row count, with `Unknown` included.
- Added tests verify the No Power Supply sum against the two exact categories and Emergency against its exact category.
- Added tests cover inclusive bounds, empty selected ranges, missing/invalid dates, daily chronological counts, zero-count days, duration validity, and recent activity period consistency.
- `python -m py_compile app/streamlit_app.py` — passed.
- `python -m pytest -q` — 42 passed.
- Streamlit AppTest — 0 exceptions; 4 Plotly charts rendered.

## Screenshots and limitations

No browser screenshot was captured; browser automation was unavailable. AppTest is a render check, not visual screenshot validation. Actual durations are derived from timestamps and therefore reflect record completion timestamps, not an operational live SLA feed. Existing project warnings (pandas deprecations and pytest cache permission warning) remain outside this focused UI task.
