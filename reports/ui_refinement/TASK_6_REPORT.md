# GRIDINTEL SLA & Resolution Tracking — Task 6 Report

## Inspected files and existing behavior

Reviewed `app/streamlit_app.py`, `src/sla_monitor.py`, `src/resolution_regressor.py`, `src/inference.py`, `src/metrics_lite.py`, model manifest, SLA tests, Phase 4 validation report and Task 5 report.

- `compute_sla_table` resolves sub-type first, then complaint-type fallback. A rule is `matched` only when one candidate remains; multiple candidates are `ambiguous`; missing mappings and uncomputable deadlines are `unmatched`.
- `classify_sla_status` returns `resolved_within_sla`, `resolved_after_sla`, `overdue`, `possible_breach_zone`, `approaching_deadline`, `on_track`, and `no_applicable_rule`.
- Actual duration is derived from registered and completion timestamps; invalid/missing and negative durations are excluded from actual-duration statistics.
- The resolution model returns `resolution_hours_pred` from the inference pipeline. It is not used as actual duration or to assert a breach.
- Open/overdue states need registration timestamp, applicable deadline, completion status/timestamp and a reference `now`. The UI retains the existing historical reference option (latest selected record + 60 days) or current time.
- Working-day deadline calculation skips Sundays according to the existing engine; no public holiday calendar is provided.

## Implemented UI

- Added inclusive reporting-date filter and category/circle/division/subdivision multiselects applied before SLA calculation.
- The existing SLA engine supplies statuses and deadlines; added compliant/breach/ambiguity KPIs, with compliance and breach rates using only resolved records with applicable, non-ambiguous rules as denominator.
- Added status distribution, actual resolution histogram and category median-duration chart. Actual completed durations remain separate from model estimates.
- Added attention queue and dedicated ambiguous/unmatched manual-review expander with existing rule IDs, periods, deadlines and notes where available.
- Added clear definitions and public-holiday limitation text. Ambiguous cases are never included in compliant or confirmed-breach rates.

## KPI definitions

- Total complaints: rows evaluated after selected filters and configured sample cap.
- SLA compliant: `resolved_within_sla` count.
- Confirmed breach: `resolved_after_sla` count. Open `overdue` is shown separately in the attention queue.
- Ambiguous/unmatched: `possible_breach_zone` plus `no_applicable_rule`.
- SLA percentages: compliant or resolved-after-deadline count divided by the sum of those two statuses only.
- Mean actual resolution: valid, finite, non-negative completed-minus-registered hours, with eligible record count shown.

## Tests and validation

- `python -m py_compile app/streamlit_app.py` — passed.
- `python -m pytest -q` — **46 passed**.
- SLA page AppTest — **0 exceptions**.

## Limitations

- SLA computation remains button-triggered; AppTest did not execute the compute interaction.
- Predicted resolution values are not generated for the whole filtered table by this page and therefore are not shown alongside actuals.
- Public holidays are not accounted for by the existing backend.
- Browser screenshots and narrow-viewport visual inspection were not performed.

## Backend preservation

No model, inference, SLA engine, preprocessing, training or other application section was changed. No model artifacts or prediction schemas were modified.

## Task 6.1 operational verification addendum

### Manual/interactive checks performed

- Launched the app with `python -m streamlit run app/streamlit_app.py`; Streamlit started successfully at `http://localhost:8502` (port 8501 was already occupied by another running app session).
- Used Streamlit AppTest to navigate to SLA & Resolution Tracking, inspected its date range and four category/administrative multiselects, then clicked **Compute SLA status**.
- The compute interaction completed with **0 exceptions**, **2 tables** (attention and manual-review queues) and **3 charts** (status distribution plus two actual-resolution analyses).
- AppTest rendered the filters for the full validation coverage and the existing cached validation split.

### Filter and reconciliation status

The page constructs its filtered dataframe from inclusive normalized complaint dates, applies category/circle/division/subdivision selections to that dataframe, then passes the resulting rows to `compute_sla_table`. All summaries, charts and queues are derived from the resulting SLA table. Compliance and confirmed breach percentages use only `resolved_within_sla + resolved_after_sla`; ambiguous/unmatched and open cases are excluded. Actual duration uses completed minus registered timestamps, with missing, invalid and negative durations removed. No predicted resolution values are mixed into actual duration analysis.

The compute interaction was verified on the default selected range. Changing each widget to a different value, the empty-filter state, and a specifically empty date range were not individually browser-driven in this environment; these remain manual browser checks.

### Browser evidence

No screenshots were captured. Although the Streamlit server launched, no browser automation/screenshot facility was available to inspect desktop or narrow viewport rendering. No browser-level visual claim is made.

### Final regression checks

- `python -m py_compile app/streamlit_app.py` — passed.
- `python -m pytest -q` — **46 passed** (217 existing warnings, including pandas deprecations and pytest cache permission warnings).
- SLA AppTest compute interaction — **0 exceptions**; two result tables and three charts rendered.

### Scope confirmation

Only the Task 6 SLA page was modified for the prior implementation. No ML, inference, SLA calculation, resolution calculation, model artifacts or training files were changed during Task 6.1 verification.
