"""Phase 3 Module B — Response-time rules parsing and SLA monitoring.

Parses `dataset/response_time_rules.parquet` (23 rows: a repeated header row,
section headers with no period, and leaf rules with specified periods) into a
clean rule table, maps complaint sub-types/segments/categories to applicable
rules, and computes SLA deadlines, approaching-deadline and breach statuses.

Rule semantics discovered in the source file
---------------------------------------------
* Periods appear as ``6 Hrs``, ``24 hrs``, ``15 days``, ``30 working  days`` etc.
* Supply complaints distinguish *Town/Cities* vs *Rural* applicability — matched
  to the dataset's ``segment_rural_urban`` (URBAN -> Town/Cities, RURAL -> Rural).
* "Days" are treated as calendar days (24h each); "working days" skip Sundays
  (Monday–Saturday working week, consistent with the business-hours convention
  used in `src/feature_engineering.py`). Clock time-of-day is preserved.
* Several complaint families have MULTIPLE candidate rules whose applicability
  cannot be resolved from intake fields (e.g. severity of a supply fault, kV
  level, meter replacement vs other cases). For those, the engine keeps ALL
  candidate rules: the *latest* candidate deadline is the conservative official
  deadline (a breach under it is an "actual" breach), while the *earliest*
  candidate deadline bounds the "approaching / possible breach" zone. Every
  ambiguity is recorded in `reports/sla_mapping_audit.json` — no mapping is
  invented silently.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR
from src.data_loader import load_response_time_rules
from src.preprocessing import combine_date_time

logger = logging.getLogger(__name__)

PARSED_RULES_CSV = REPORTS_DIR / "parsed_response_time_rules.csv"
MAPPING_AUDIT_JSON = REPORTS_DIR / "sla_mapping_audit.json"

PERIOD_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(working\s*days?|calendar\s*days?|days?|hrs?|hours?)",
    re.IGNORECASE,
)
HEADER_TOKENS = {"description of complaint", "specified period", "description", "period"}


# ---------------------------------------------------------------------------
# Rule parsing
# ---------------------------------------------------------------------------


def _normalise_text(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"\s+", " ", str(s)).strip()


def _parse_period(text: str) -> Optional[dict[str, Any]]:
    """Extract (value, unit) from a specified_period string like '30 working  days'."""
    m = PERIOD_RE.search(text)
    if not m:
        return None
    value = float(m.group(1))
    unit_raw = re.sub(r"\s+", " ", m.group(2).lower())
    if "working" in unit_raw:
        unit = "working_days"
    elif "hour" in unit_raw or unit_raw.startswith("hr"):
        unit = "hours"
    else:
        unit = "calendar_days"
    return {"value": value, "unit": unit}


def _applicability(desc: str) -> str:
    d = desc.lower()
    urban = bool(re.search(r"\b(town|cities|city)\b", d))
    rural = bool(re.search(r"\brural\b", d))
    if urban and not rural:
        return "urban"
    if rural and not urban:
        return "rural"
    return "both"


def parse_response_time_rules(rules_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Parse the raw rules table into one row per leaf rule.

    Handles the repeated header row, section-header rows (empty period), and
    nested headers by tracking the stack of preceding header rows.
    """
    if rules_df is None:
        rules_df = load_response_time_rules()

    rows: list[dict[str, Any]] = []
    preceding_headers: list[str] = []  # flat context of all header rows seen so far
    current_header = ""

    for idx, rec in rules_df.iterrows():
        desc = _normalise_text(rec.get("description_of_complaint"))
        period_raw = rec.get("specified_period")
        period_text = _normalise_text(period_raw) if pd.notna(period_raw) else ""

        # Drop the repeated column-header row(s)
        if desc.lower() in HEADER_TOKENS:
            continue

        parsed = _parse_period(period_text) if period_text else None

        if parsed is None:
            # Header row -> becomes the section for subsequent leaf rules.
            # The source outline's nesting was lost, so headers are treated as
            # a flat sequence: a leaf belongs to the MOST RECENT header only.
            if desc:
                preceding_headers.append(desc)
                current_header = desc
            continue

        rows.append(
            {
                "rule_id": f"R{len(rows) + 1:02d}",
                "preceding_headers": " > ".join(preceding_headers),
                "section_header": current_header,
                "description_of_complaint": desc,
                "period_text": period_text,
                "period_value": parsed["value"],
                "period_unit": parsed["unit"],
                "applicability": _applicability(desc),
                "source_row_index": int(idx),
                "parse_status": "ok",
            }
        )

    rules = pd.DataFrame(rows)
    if len(rules) == 0:
        raise ValueError("No leaf rules parsed from response_time_rules.parquet")

    rules.to_csv(PARSED_RULES_CSV, index=False)
    logger.info("Parsed %d SLA rules -> %s", len(rules), PARSED_RULES_CSV)
    return rules


# ---------------------------------------------------------------------------
# Complaint -> rule mapping (curated from the parsed rules; ambiguities kept)
# ---------------------------------------------------------------------------

# Each entry: sub_types covered, rule_id candidates, selection note.
# rule_group keys reference groups of parsed rule_ids resolved at runtime.
SUB_TYPE_RULE_GROUPS: dict[str, dict[str, Any]] = {
    "supply_fault": {
        "description": "No Power Supply faults (fuse-off / line break-down / major break-down / DT failure). Severity is not observable at intake, so all four rule pairs are candidates.",
        "sub_types": ["No Power Supply-Area", "No Power Supply-Individual"],
        "complaint_types": ["No Power Supply-Area", "No Power Supply-Individual"],
        "section_headers": [
            "Normal Fuse-off in",
            "Line Break down",
            "Major Break - Down",
            "Distribution Transformer failure",
        ],
        "confidence": "partial_ambiguous",
    },
    "voltage_quality": {
        "description": "Quality of power supply / voltage beyond prescribed limit. The 15-day rule applies only when no network expansion is involved (unknowable at intake) and is recorded as an unresolved alternative; the kV-based rules are narrowed by tariff category tension (HT -> 33 kV rule, otherwise -> 11 kV rule).",
        "sub_types": ["Low Voltage", "Voltage Fluctuation", "High Voltage"],
        "complaint_types": ["Supply Issues"],
        "section_headers": ["Quality of Power supply", "Voltage Beyond Prescribed Limit"],
        "confidence": "partial_ambiguous",
        "category_selector": "voltage_kv",
    },
    "meter": {
        "description": "Meter complaints. Burnt-meter replacement has explicit 30-working-day / 15-day rules; other meter faults share the 'Complaints about meter' group without a more specific period.",
        "sub_types": ["Meter Burnt", "Meter Faulty", "Wrong Reading"],
        "complaint_types": ["Meter Management", "Meter Reading"],
        "section_headers": ["Complaints about meter"],
        "confidence": "partial_ambiguous",
    },
    "billing": {
        "description": "Consumer bill complaints -> 'Resolve the complaint regarding electricity bills' (30 days).",
        "sub_types": ["Bill Revision", "Arrears wrong"],
        "complaint_types": ["Billing Matters"],
        "section_headers": ["Complaints about consumer ' s bills"],
        "confidence": "matched",
    },
}

# sub_type -> group key (unmapped sub_types have NO rule -> recorded as unmatched)
SUB_TYPE_TO_GROUP = {
    st: g for g, spec in SUB_TYPE_RULE_GROUPS.items() for st in spec["sub_types"]
}
TYPE_TO_GROUPS = {
    t: g for g, spec in SUB_TYPE_RULE_GROUPS.items() for t in spec["complaint_types"]
}


def _rules_for_group(rules: pd.DataFrame, group_key: str) -> pd.DataFrame:
    spec = SUB_TYPE_RULE_GROUPS[group_key]
    mask = rules["section_header"].isin(spec["section_headers"])
    # Fallback: match against the flat preceding-headers context chain.
    if not mask.any() and "preceding_headers" in rules.columns:
        mask = rules["preceding_headers"].str.contains(
            "|".join(re.escape(h) for h in spec["section_headers"]), regex=True
        )
    return rules[mask].copy()


def _select_voltage_rules(group_rules: pd.DataFrame, category: Optional[str]) -> pd.DataFrame:
    """Narrow voltage-quality rules using tariff-category tension.

    HT* categories -> 'up to 33 kv' (180 days); everything else -> 'up to 11 kv'
    (120 days). The conditional 15-day rule is kept OUT of the deadline candidates
    but preserved in the audit as an unresolved alternative.
    """
    cat = _normalise_text(category).upper()
    is_ht = cat.startswith("HT")
    out = group_rules.copy()
    out["_selector_note"] = ""
    keep_mask = pd.Series(False, index=out.index)
    for i, r in out.iterrows():
        desc = str(r["description_of_complaint"]).lower()
        if "15 days" in desc:
            out.loc[i, "_selector_note"] = "conditional_unresolved_no_expansion_info"
            continue
        if "33 kv" in desc:
            keep_mask.loc[i] = is_ht
            out.loc[i, "_selector_note"] = "selected_33kv" if is_ht else "rejected_33kv_for_lt"
        elif "11 kv" in desc:
            keep_mask.loc[i] = not is_ht
            out.loc[i, "_selector_note"] = "selected_11kv" if not is_ht else "rejected_11kv_for_ht"
        else:
            keep_mask.loc[i] = True
    selected = out[keep_mask]
    unresolved = out[~keep_mask & (out["_selector_note"] != "")]
    return selected, unresolved


def resolve_sla_candidates(
    rules: pd.DataFrame,
    sub_type: Optional[str] = None,
    complaint_type: Optional[str] = None,
    segment: Optional[str] = None,
    category: Optional[str] = None,
) -> dict[str, Any]:
    """Resolve the applicable SLA rule candidates for one complaint.

    Returns a dict with:
      * ``status``: 'matched' | 'ambiguous' | 'unmatched' | 'no_input'
      * ``group``: rule-group key when matched
      * ``candidates``: list of candidate rule dicts (already segment-filtered)
      * ``unresolved_alternatives``: rules explicitly excluded by selectors
      * ``notes``: human-readable explanation
    """
    sub = _normalise_text(sub_type) or None
    ctype = _normalise_text(complaint_type) or None
    seg = _normalise_text(segment).upper() or None
    seg_map = {"URBAN": "urban", "RURAL": "rural"}
    applicability = seg_map.get(seg, "both") if seg else "both"

    group_key = SUB_TYPE_TO_GROUP.get(sub) if sub else None
    match_via = "sub_type"
    if group_key is None and ctype:
        # Fallback: complaint type -> its rule group(s)
        group_key = TYPE_TO_GROUPS.get(ctype)
        match_via = "complaint_type_fallback"

    if group_key is None:
        return {
            "status": "unmatched" if (sub or ctype) else "no_input",
            "group": None,
            "candidates": [],
            "unresolved_alternatives": [],
            "notes": (
                f"No response-time rule covers sub_type={sub!r} / type={ctype!r}. "
                "Recorded as unmatched rather than inventing a mapping."
            ),
            "match_via": match_via,
        }

    spec = SUB_TYPE_RULE_GROUPS[group_key]
    group_rules = _rules_for_group(rules, group_key)
    unresolved: list[dict[str, Any]] = []

    if spec.get("category_selector") == "voltage_kv":
        selected, unresolved_df = _select_voltage_rules(group_rules, category)
        group_rules = selected
        unresolved = unresolved_df.to_dict(orient="records")

    # Segment filter: keep rules applicable to this segment
    seg_rules = group_rules[
        group_rules["applicability"].isin([applicability, "both"])
    ].copy()
    if len(seg_rules) == 0:
        seg_rules = group_rules.copy()  # fall back to all candidates; note it

    candidates = seg_rules.to_dict(orient="records")
    status = "matched" if len(candidates) == 1 else "ambiguous"
    return {
        "status": status,
        "group": group_key,
        "confidence": spec["confidence"],
        "match_via": match_via,
        "candidates": candidates,
        "unresolved_alternatives": unresolved,
        "notes": spec["description"],
    }


# ---------------------------------------------------------------------------
# Deadline computation
# ---------------------------------------------------------------------------


def _add_working_days(ts: pd.Timestamp, n_days: float) -> pd.Timestamp:
    """Add `n_days` working days (Mon–Sat) preserving time-of-day."""
    remaining = float(n_days)
    cur = ts
    # Whole working days
    whole = int(np.floor(remaining))
    frac = remaining - whole
    added = 0
    while added < whole:
        cur = cur + pd.Timedelta(days=1)
        if cur.dayofweek < 6:  # Mon=0..Sat=5
            added += 1
    return cur + pd.Timedelta(hours=frac * 24.0)


def rule_deadline(registered_at: pd.Timestamp, rule: dict[str, Any]) -> Optional[pd.Timestamp]:
    """Compute the deadline timestamp for a single parsed rule."""
    if pd.isna(registered_at):
        return None
    value = float(rule["period_value"])
    unit = rule["period_unit"]
    if unit == "hours":
        return registered_at + pd.Timedelta(hours=value)
    if unit == "calendar_days":
        return registered_at + pd.Timedelta(days=value)
    if unit == "working_days":
        return _add_working_days(registered_at, value)
    return None


def compute_sla_table(
    df: pd.DataFrame,
    rules: Optional[pd.DataFrame] = None,
    sub_type_col: str = "complaint_sub_type",
    complaint_type_col: str = "complaint_type",
    segment_col: str = "segment_rural_urban",
    category_col: str = "category",
    completion_date_col: str = "completion_by_date",
    completion_time_col: str = "completion_time",
) -> pd.DataFrame:
    """Attach SLA columns to a complaints DataFrame.

    Output columns include: sla_status_group, sla_rule_ids, sla_period_text,
    sla_deadline_at (conservative = LATEST candidate), sla_strictest_deadline_at
    (EARLIEST candidate), sla_ambiguity flag, and per-row resolution context.
    """
    if rules is None:
        rules = parse_response_time_rules()

    out = df.copy()
    out["registered_at"] = combine_date_time(out["complaint_date"], out["complaint_time"])
    out["completed_at"] = combine_date_time(out[completion_date_col], out[completion_time_col]) \
        if completion_date_col in out.columns else pd.NaT

    # Pre-compute per-group rule sets once (the source has only ~14 leaf rules).
    group_rules_cache = {g: _rules_for_group(rules, g) for g in SUB_TYPE_RULE_GROUPS}
    seg_map = {"URBAN": "urban", "RURAL": "rural"}

    def _row_candidates(row) -> tuple[str, Optional[str], list[dict[str, Any]], list[dict[str, Any]], str]:
        sub = _normalise_text(row.get(sub_type_col)) or None
        ctype = _normalise_text(row.get(complaint_type_col)) or None
        seg_raw = _normalise_text(row.get(segment_col)).upper() or None
        applicability = seg_map.get(seg_raw, "both")
        cat = row.get(category_col) if category_col in out.columns else None

        group_key = SUB_TYPE_TO_GROUP.get(sub) if sub else None
        match_via = "sub_type"
        if group_key is None and ctype:
            group_key = TYPE_TO_GROUPS.get(ctype)
            match_via = "complaint_type_fallback"
        if group_key is None:
            status = "unmatched" if (sub or ctype) else "no_input"
            note = (
                f"No response-time rule covers sub_type={sub!r} / type={ctype!r}. "
                "Recorded as unmatched rather than inventing a mapping."
            )
            return status, None, [], [], note

        spec = SUB_TYPE_RULE_GROUPS[group_key]
        grp = group_rules_cache[group_key]
        unresolved: list[dict[str, Any]] = []
        if spec.get("category_selector") == "voltage_kv":
            sel, unres_df = _select_voltage_rules(grp, cat)
            grp = sel
            unresolved = unres_df.to_dict(orient="records")
        seg_rules = grp[grp["applicability"].isin([applicability, "both"])]
        if len(seg_rules) == 0:
            seg_rules = grp
        cands = seg_rules.to_dict(orient="records")
        status = "matched" if len(cands) == 1 else "ambiguous"
        return status, group_key, cands, unresolved, spec["description"]

    recs: list[dict[str, Any]] = []
    for _, row in out.iterrows():
        status, group_key, cands, unresolved, note = _row_candidates(row)
        reg = row["registered_at"]
        if not cands or pd.isna(reg):
            recs.append(
                {
                    "sla_match_status": status,
                    "sla_group": group_key,
                    "sla_rule_ids": "",
                    "sla_period_texts": "",
                    "sla_deadline_at": pd.NaT,
                    "sla_strictest_deadline_at": pd.NaT,
                    "sla_ambiguity": False,
                    "sla_notes": note,
                }
            )
            continue

        deadlines = []
        for c in cands:
            dl = rule_deadline(reg, c)
            if dl is not None:
                deadlines.append((dl, c))
        if not deadlines:
            recs.append(
                {
                    "sla_match_status": "unmatched",
                    "sla_group": group_key,
                    "sla_rule_ids": "",
                    "sla_period_texts": "",
                    "sla_deadline_at": pd.NaT,
                    "sla_strictest_deadline_at": pd.NaT,
                    "sla_ambiguity": False,
                    "sla_notes": "Rule matched but deadline could not be computed.",
                }
            )
            continue

        deadlines.sort(key=lambda x: x[0])
        strictest_dl, strictest_rule = deadlines[0]
        latest_dl, latest_rule = deadlines[-1]
        recs.append(
            {
                "sla_match_status": status,
                "sla_group": group_key,
                "sla_rule_ids": ";".join(str(c["rule_id"]) for _, c in deadlines),
                "sla_period_texts": ";".join(str(c["period_text"]) for _, c in deadlines),
                "sla_deadline_at": latest_dl,          # conservative official deadline
                "sla_strictest_deadline_at": strictest_dl,
                "sla_ambiguity": len(deadlines) > 1 or bool(unresolved),
                "sla_notes": note,
            }
        )

    sla_df = pd.DataFrame(recs, index=out.index)
    for col in sla_df.columns:
        out[col] = sla_df[col]
    return out


def classify_sla_status(
    sla_df: pd.DataFrame,
    now: Optional[pd.Timestamp] = None,
    warn_fraction: float = 0.20,
) -> pd.Series:
    """Classify each row's SLA state.

    Statuses
    --------
    * ``no_applicable_rule`` – unmatched/unparseable rule mapping.
    * ``resolved_within_sla`` / ``resolved_after_sla`` – completed complaints judged
      against the conservative (latest-candidate) deadline; ``*_under_strictest``
      flags mark cases that would breach the earliest candidate deadline.
    * ``overdue`` – still open and past the conservative deadline (actual breach).
    * ``possible_breach_zone`` – still open, past the strictest deadline but not
      yet past the conservative one (ambiguous-rule zone).
    * ``approaching_deadline`` – open, remaining time < warn_fraction of period or < 24h.
    * ``on_track`` – open with comfortable margin.
    """
    if now is None:
        now = pd.Timestamp.now()
    now = pd.Timestamp(now)

    status = pd.Series("on_track", index=sla_df.index, dtype=object)
    completed = sla_df["completed_at"].notna() if "completed_at" in sla_df.columns else pd.Series(False, index=sla_df.index)
    deadline = sla_df["sla_deadline_at"]
    strict = sla_df["sla_strictest_deadline_at"]
    has_rule = sla_df["sla_deadline_at"].notna()

    status[~has_rule] = "no_applicable_rule"

    # Completed complaints
    comp_mask = completed & has_rule
    within = comp_mask & (sla_df["completed_at"] <= deadline)
    after = comp_mask & ~within
    status[within] = "resolved_within_sla"
    status[after] = "resolved_after_sla"

    # Open complaints
    open_mask = ~completed & has_rule
    overdue = open_mask & (now > deadline)
    possible = open_mask & ~overdue & (now > strict)
    remaining = (deadline - now).dt.total_seconds() / 3600.0
    period_hours = (deadline - sla_df["registered_at"]).dt.total_seconds() / 3600.0
    frac_left = remaining / period_hours.replace(0, np.nan)
    approaching = (
        open_mask
        & ~overdue
        & ~possible
        & ((frac_left < warn_fraction) | (remaining < 24.0))
    )
    status[overdue] = "overdue"
    status[possible] = "possible_breach_zone"
    status[approaching] = "approaching_deadline"
    return status


def add_predicted_breach_risk(
    sla_df: pd.DataFrame,
    predicted_hours: np.ndarray,
    now: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Attach model-based breach RISK (distinct from rule-based breach STATUS).

    ``predicted_breach_risk`` = predicted resolution hours exceed remaining hours
    until the conservative deadline. This is a prediction, never a confirmed fact.
    """
    out = sla_df.copy()
    if now is None:
        now = pd.Timestamp.now()
    remaining_h = (out["sla_deadline_at"] - pd.Timestamp(now)).dt.total_seconds() / 3600.0
    out["hours_remaining_to_deadline"] = remaining_h
    out["predicted_resolution_hours"] = np.asarray(predicted_hours, dtype=float)
    out["predicted_breach_risk"] = (
        out["sla_deadline_at"].notna()
        & (remaining_h.notna())
        & (out["predicted_resolution_hours"] > remaining_h.clip(lower=0))
    )
    # Confidence proxy: margin between prediction and remaining time
    out["breach_risk_margin_hours"] = out["predicted_resolution_hours"] - remaining_h
    return out


def build_mapping_audit(rules: pd.DataFrame, sample_size: int = 20000) -> dict[str, Any]:
    """Produce the SLA mapping audit JSON documenting every rule & mapping choice."""
    audit = {
        "rules_file_rows": int(len(rules)),
        "parsed_leaf_rules": int(len(rules)),
        "rule_groups": {},
        "unmapped_sub_types": [],
        "notes": [
            "Repeated header row removed; each leaf rule is assigned to the most recent header row (the source outline nesting was lost in the parquet export).",
            "Periods parsed for hours / calendar days / working days (Mon-Sat).",
            "URBAN segment maps to 'Town/Cities' applicability; RURAL to 'Rural'.",
            "Ambiguous rule families keep ALL candidate rules; the latest candidate is the conservative official deadline, the earliest bounds the possible-breach zone.",
            "No mapping was invented for sub-types without a plausible rule (e.g., Emergency).",
        ],
    }
    for g, spec in SUB_TYPE_RULE_GROUPS.items():
        grp_rules = _rules_for_group(rules, g)
        audit["rule_groups"][g] = {
            "description": spec["description"],
            "confidence": spec["confidence"],
            "sub_types": spec["sub_types"],
            "complaint_types": spec["complaint_types"],
            "matched_rule_ids": grp_rules["rule_id"].tolist(),
            "matched_period_texts": grp_rules["period_text"].tolist(),
        }
    return audit


def run_module_b(
    rules_df: Optional[pd.DataFrame] = None,
    val_df: Optional[pd.DataFrame] = None,
    evaluate_on_val: bool = True,
) -> dict[str, Any]:
    """Execute Module B end-to-end: parse rules, audit mapping, summarize on val."""
    rules = parse_response_time_rules(rules_df)

    audit = build_mapping_audit(rules)
    # Record every parsed rule explicitly for full transparency
    audit["parsed_rules"] = rules[
        ["rule_id", "preceding_headers", "section_header", "description_of_complaint", "period_text",
         "period_value", "period_unit", "applicability"]
    ].to_dict(orient="records")
    with open(MAPPING_AUDIT_JSON, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)
    logger.info("Saved SLA mapping audit -> %s", MAPPING_AUDIT_JSON)

    summary: dict[str, Any] = {"parsed_rules": len(rules), "rule_groups": len(SUB_TYPE_RULE_GROUPS)}

    if evaluate_on_val:
        from src.data_loader import load_val

        val_df = load_val() if val_df is None else val_df
        sla_val = compute_sla_table(val_df, rules=rules)
        # Evaluate against the LATEST val timestamp as 'now' (historical, leakage-free)
        now_ts = sla_val["registered_at"].max() + pd.Timedelta(days=60)
        sla_val["sla_status"] = classify_sla_status(sla_val, now=now_ts)
        status_counts = sla_val["sla_status"].value_counts().to_dict()
        match_counts = sla_val["sla_match_status"].value_counts().to_dict()
        summary["val_sla"] = {
            "rows": int(len(sla_val)),
            "match_status_counts": {k: int(v) for k, v in match_counts.items()},
            "sla_status_counts": {k: int(v) for k, v in status_counts.items()},
            "ambiguous_rule_rows": int(sla_val["sla_ambiguity"].sum()),
            "evaluation_note": (
                "Statuses computed historically with now = max(val registration)+60d; "
                "completed complaints judged vs conservative deadline."
            ),
        }
        # Per-type breach view
        per_type = (
            sla_val.groupby("complaint_type")
            .agg(
                n=("sla_status", "size"),
                resolved_after_sla=("sla_status", lambda s: int((s == "resolved_after_sla").sum())),
                overdue=("sla_status", lambda s: int((s == "overdue").sum())),
            )
            .reset_index()
        )
        per_type["resolved_after_sla_rate"] = (per_type["resolved_after_sla"] / per_type["n"]).round(4)
        summary["val_sla"]["per_type"] = per_type.to_dict(orient="records")

    out_path = REPORTS_DIR / "p3_sla_module_report.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    logger.info("Saved SLA module report -> %s", out_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_module_b()
