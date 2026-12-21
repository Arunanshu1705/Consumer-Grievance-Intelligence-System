"""CGIS Phase 3 — Streamlit control-room dashboard.

Run:  streamlit run app/streamlit_app.py

All models are loaded once (cached) — nothing is retrained at startup.
Predictions vs confirmed facts are visually distinguished throughout:
  * MODEL PREDICTION  — output of the trained pipelines (type, office, emergency,
                       resolution hours, breach risk).
  * RULE-BASED FACT   — SLA deadline/status computed deterministically from the
                       utility's published response-time rules.
  * HEURISTIC SIGNAL  — probable duplicates / outage-cluster candidates (evidence
                       scores, never confirmed events).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import inference, sla_monitor  # noqa: E402
from src.config import MODELS_DIR, REPORTS_DIR  # noqa: E402
from src.data_loader import load_test, load_train, load_val  # noqa: E402
from src.preprocessing import combine_date_time  # noqa: E402

st.set_page_config(page_title="CGIS Control Room", page_icon="⚡", layout="wide")

PRED_STYLE = "background-color:#e8f0fe;border-left:4px solid #1a73e8;padding:8px 12px;border-radius:4px;"
FACT_STYLE = "background-color:#e6f4ea;border-left:4px solid #137333;padding:8px 12px;border-radius:4px;"
HEUR_STYLE = "background-color:#fef7e0;border-left:4px solid #b06000;padding:8px 12px;border-radius:4px;"


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading model bundles...")
def get_models() -> dict:
    return {
        "complaint": inference.load_model_bundle("best_complaint_classifier.joblib"),
        "office": inference.load_model_bundle("best_office_router.joblib"),
        "emergency": inference.load_model_bundle("best_emergency_detector.joblib"),
        "resolution": inference.load_model_bundle("best_resolution_regressor.joblib"),
    }


@st.cache_resource(show_spinner="Building past-volume index over complaint history...")
def get_history_index():
    return inference._history_index()


@st.cache_resource(show_spinner="Loading inference assets (vocab/medians)...")
def get_assets():
    return inference.ensure_inference_assets()


@st.cache_data(show_spinner=False)
def get_split(name: str) -> pd.DataFrame:
    return {"train": load_train, "val": load_val, "test": load_test}[name]()


@st.cache_data(show_spinner=False)
def get_sla_rules():
    return sla_monitor.parse_response_time_rules()


def _read_json(name: str) -> dict:
    p = REPORTS_DIR / name
    if p.exists():
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def prediction_panel(title: str, value: str, detail: str = "") -> None:
    st.markdown(
        f'<div style="{PRED_STYLE}"><b>{title}</b><br/>{value}'
        + (f"<br/><small>{detail}</small>" if detail else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def fact_panel(title: str, value: str, detail: str = "") -> None:
    st.markdown(
        f'<div style="{FACT_STYLE}"><b>{title}</b><br/>{value}'
        + (f"<br/><small>{detail}</small>" if detail else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def heuristic_panel(title: str, value: str, detail: str = "") -> None:
    st.markdown(
        f'<div style="{HEUR_STYLE}"><b>{title}</b><br/>{value}'
        + (f"<br/><small>{detail}</small>" if detail else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def prob_bar(labels: list[str], probs: np.ndarray, highlight: int | None = None) -> None:
    order = np.argsort(-probs)[:5]
    for i in order:
        pct = float(probs[i]) * 100
        mark = " &larr; predicted" if i == highlight else ""
        st.progress(min(pct / 100.0, 1.0), text=f"{labels[i]} — {pct:.1f}%{mark}")


def score_records(df: pd.DataFrame) -> pd.DataFrame:
    """Run all model predictions on intake rows; returns enriched DataFrame."""
    models = get_models()
    preds = inference.run_all_predictions(df, index=get_history_index())
    out = df.copy()
    out["pred_complaint_type"] = preds.get("complaint_type", [None] * len(df))
    out["pred_office"] = preds.get("office", [None] * len(df))
    out["pred_emergency_prob"] = preds.get("emergency_prob")
    out["pred_emergency_flag"] = preds.get("emergency_flag")
    out["pred_resolution_hours"] = preds.get("resolution_hours_pred")
    return out


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("Consumer Grievance Intelligence System — Control Room")
st.caption(
    "Phase 3 dashboard · predictions are MODEL OUTPUTS, SLA statuses are RULE-BASED, "
    "duplicate/outage flags are HEURISTIC signals for analyst review."
)

tab_overview, tab_single, tab_batch, tab_sla, tab_clusters = st.tabs(
    ["Overview & Performance", "Single Complaint", "Batch Scoring", "SLA Monitor", "Duplicates & Outages"]
)

# ============================ TAB 1: Overview ================================
with tab_overview:
    st.header("System overview")
    c1, c2, c3, c4 = st.columns(4)
    try:
        tr = get_split("train")
        va = get_split("val")
        te = get_split("test")
        c1.metric("Train complaints", f"{len(tr):,}")
        c2.metric("Validation", f"{len(va):,}")
        c3.metric("Test (intake-only)", f"{len(te):,}")
        c4.metric("SLA rules parsed", "14")
    except Exception as exc:  # dataset not downloaded yet
        st.warning(f"Dataset not loaded: {exc}")

    st.subheader("Model performance (chronological validation)")
    cmp_path = REPORTS_DIR / "phase2_model_comparison.csv"
    if cmp_path.exists():
        cmp_df = pd.read_csv(cmp_path)
        winners = (
            cmp_df.sort_values("macro_f1", ascending=False)
            .groupby("task")
            .head(3)
        )
        st.dataframe(
            winners[
                ["task", "model", "feature_config", "imbalance_strategy",
                 "accuracy", "macro_f1", "weighted_f1", "pr_auc"]
            ],
            use_container_width=True,
        )
    res_report = _read_json("p3_resolution_regression_report.json")
    if res_report:
        st.subheader("Resolution-time regression (Module A)")
        m = res_report.get("val_metrics_overall", {})
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Best model", res_report.get("best_model", "—"))
        r2.metric("MAE (hours)", m.get("mae_hours", "—"))
        r3.metric("Median AE (hours)", m.get("median_ae_hours", "—"))
        r4.metric("R²", m.get("r2", "—"))
        if res_report.get("val_metrics_by_complaint_type"):
            st.dataframe(
                pd.DataFrame(res_report["val_metrics_by_complaint_type"]).T.reset_index().rename(
                    columns={"index": "complaint_type"}
                ),
                use_container_width=True,
            )
    else:
        st.info("Resolution regression report not yet generated — run `python run_phase3.py --step resolution`.")

    st.subheader("Leakage & evaluation safeguards")
    st.markdown(
        """
- Inference features are restricted to intake-time fields (registration timestamp, channel,
  geography, tariff category, segment) plus **strictly-past** rolling complaint volumes.
- Completion timestamps, complaint status, actual type/sub-type and resolving office are
  never used as model inputs.
- Model selection used only the chronological validation split; the hidden test split is
  untouched by training and tuning.
- Rolling history features count only complaints registered *before* the record's timestamp.
- Ambiguous SLA rule mappings are reported, never silently invented.
"""
    )

# ============================ TAB 2: Single =================================
with tab_single:
    st.header("Single complaint intake")
    st.caption("Enter intake-time fields only — identical to what the test split provides.")

    c1, c2, c3 = st.columns(3)
    with c1:
        src = st.selectbox("Source channel", [
            "Call Centre", "IVRS", "Mobile Application", "Fuse Call Centre",
            "Customer Care Centre", "Website", "Chat Bot", "Social Media", "E-Mail", "WhatsApp",
        ])
        seg = st.selectbox("Segment", ["RURAL", "URBAN"])
        cat = st.selectbox(
            "Tariff category",
            ["DOM_OTH", "LT_GENPRPS", "LT_PMP_AGR", "LT_ALD_AGR", "SIP<22KVA", "LT_SPBLPRS",
             "MIP<110KVA", "HT_IND_M", "HTGNPR<110", "BLKSUP_DOM", "DKJ", "HT_ALD_AGR",
             "HTSPPBLPRS", "HT_IP_AGRI", "HT_PWWSP", "LT_PWWSPMP", "LT_AGR_IND", "LT_PUB_LIT",
             "HTMLFT<110", "LTOWNC<110", "HT_ALAG_IN", "LT_EV", "HT_LRG_IND", "HTGNPR>110", "LTGNPR>110"],
        )
    with c2:
        circle = st.text_input("Circle", "Cuttack")
        division = st.text_input("Division", "Cuttack City")
        subdiv = st.text_input("Sub-division", "Cuttack CSA")
    with c3:
        section = st.text_input("Section", "Cuttack SA")
        cdate = st.date_input("Complaint date", pd.Timestamp("2026-03-15").date())
        ctime = st.time_input("Complaint time", pd.Timestamp("10:30:00").time())

    if st.button("Score complaint", type="primary"):
        rec = pd.DataFrame(
            [
                {
                    "source": src,
                    "complaint_date": str(cdate),
                    "complaint_time": ctime.strftime("%H:%M:%S"),
                    "circle_name": circle,
                    "division_name": division,
                    "sub_division_name": subdiv,
                    "section_name": section,
                    "segment_rural_urban": seg,
                    "category": cat,
                }
            ]
        )
        with st.spinner("Computing intake features & running all models..."):
            try:
                preds = inference.run_all_predictions(rec, index=get_history_index())
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.stop()

        st.subheader("Model predictions")
        m1, m2, m3, m4 = st.columns(4)
        labels_t = preds.get("complaint_type_labels", [])
        probs_t = preds.get("complaint_type_probs")
        if probs_t is not None and labels_t:
            top = int(np.argmax(probs_t[0]))
            prediction_panel(
                "Complaint type (model)",
                preds["complaint_type"][0],
                f"confidence {float(probs_t[0][top]) * 100:.1f}% — probabilities are model estimates, not confirmed labels",
            )
            prob_bar(labels_t, probs_t[0], highlight=top)
        if preds.get("office"):
            ol = preds["office_labels"]
            op = preds["office_probs"][0]
            oi = int(np.argmax(op))
            prediction_panel("Recommended office (model)", preds["office"][0], f"P={float(op[oi]) * 100:.1f}%")
            prob_bar(ol, op, highlight=oi)
        if preds.get("emergency_prob") is not None:
            ep = float(preds["emergency_prob"][0])
            th = float(preds.get("emergency_threshold", 0.5))
            flag = bool(preds["emergency_flag"][0])
            color = "🔴" if flag else "🟢"
            prediction_panel(
                "Emergency risk (model)",
                f"{color} {'FLAGGED' if flag else 'not flagged'}",
                f"P(emergency)={ep:.3f} vs tuned threshold {th:.2f} — low base rate, treat as triage signal only",
            )
        if preds.get("resolution_hours_pred") is not None:
            hrs = float(preds["resolution_hours_pred"][0])
            prediction_panel(
                "Predicted resolution time (model)",
                f"{hrs:.1f} hours (~{hrs / 24:.1f} days)",
                "log-target GBDT prediction; wide error bars expected on long-tail cases",
            )

        st.subheader("SLA deadline (rule-based)")
        rules = get_sla_rules()
        # intake record has no sub_type -> resolve via predicted complaint type
        pred_type = preds.get("complaint_type", [None])[0]
        res = sla_monitor.resolve_sla_candidates(
            rules,
            complaint_type=pred_type,
            segment=seg,
            category=cat,
        )
        if res["candidates"]:
            reg_ts = pd.Timestamp(f"{cdate} {ctime.strftime('%H:%M:%S')}")
            dls = sorted(
                [d for d in (sla_monitor.rule_deadline(reg_ts, c) for c in res["candidates"]) if d is not None]
            )
            if dls:
                fact_panel(
                    "Applicable rules",
                    f"{len(dls)} candidate(s) · group='{res['group']}' · match={res['status']}",
                    "; ".join(str(c["period_text"]) for c in res["candidates"]),
                )
                st.write(f"**Conservative deadline (latest rule):** {dls[-1]}")
                st.write(f"**Strictest deadline (earliest rule):** {dls[0]}")
                if res.get("unresolved_alternatives"):
                    st.caption(
                        "Unresolved rule alternatives recorded in sla_mapping_audit.json "
                        f"({len(res['unresolved_alternatives'])} rule(s) not auto-applied)."
                    )
                # breach risk vs predicted resolution time
                if preds.get("resolution_hours_pred") is not None:
                    remaining_h = (dls[-1] - pd.Timestamp.now()).total_seconds() / 3600.0
                    risk = float(preds["resolution_hours_pred"][0]) > max(remaining_h, 0)
                    heuristic_panel(
                        "Predicted breach risk (model × rule)",
                        "⚠️ HIGH" if risk else "OK",
                        f"predicted {preds['resolution_hours_pred'][0]:.0f}h vs {remaining_h:.0f}h remaining — prediction, not a confirmed breach",
                    )
        else:
            fact_panel("SLA", "No applicable rule", res["notes"])

        st.subheader("Possible duplicates & outage context (heuristic)")
        try:
            hist = st.session_state.get("_hist_small")
            if hist is None:
                hist = load_train().tail(150000)
                st.session_state["_hist_small"] = hist
            hreg = combine_date_time(hist["complaint_date"], hist["complaint_time"])
            rec_ts = pd.Timestamp(f"{cdate} {ctime.strftime('%H:%M:%S')}")
            window = pd.Timedelta(hours=24)
            same_block = (
                (hist["section_name"].astype(str).str.strip() == section)
                & (hist["category"].astype(str).str.strip() == cat)
                & (hist["source"].astype(str).str.strip() == src)
            )
            near = hist[same_block & (hreg - rec_ts).abs() <= window]
            if len(near):
                heuristic_panel(
                    "Similar complaints (same section+category+source, ±24h)",
                    f"{len(near)} found",
                    "Probable duplicates need human review — identical intake signature is suggestive, not proof.",
                )
                st.dataframe(
                    near[["complaint_date", "complaint_time", "source", "category", "section_name"]].head(10),
                    use_container_width=True,
                )
            else:
                st.caption("No matching complaints in the recent-history window.")
        except Exception as exc:
            st.caption(f"Duplicate context unavailable: {exc}")

# ============================ TAB 3: Batch ==================================
with tab_batch:
    st.header("Batch scoring")
    st.caption("Scores a sample of real complaints with all Phase-3 models.")
    b1, b2 = st.columns(2)
    split = b1.selectbox("Split", ["val", "test"], key="batch_split")
    n = b2.slider("Sample size", 10, 500, 50, key="batch_n")
    seed = b2.number_input("Random seed", 42, key="batch_seed")

    if st.button("Run batch scoring", type="primary"):
        df = get_split(split)
        sample = df.sample(n=min(n, len(df)), random_state=int(seed))
        with st.spinner("Building causal features & scoring (first run may take a minute)..."):
            try:
                scored = score_records(sample.reset_index(drop=True))
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")
                st.stop()
        show_cols = [
            "complaint_date", "complaint_time", "source", "circle_name", "division_name",
            "section_name", "segment_rural_urban", "category",
        ]
        if "complaint_type" in scored.columns:
            show_cols += ["complaint_type", "pred_complaint_type"]
        show_cols += ["pred_office", "pred_emergency_prob", "pred_emergency_flag", "pred_resolution_hours"]
        show_cols = [c for c in dict.fromkeys(show_cols) if c in scored.columns]
        st.dataframe(scored[show_cols], use_container_width=True)
        st.download_button(
            "Download scored CSV",
            scored[show_cols].to_csv(index=False),
            file_name=f"cgis_scored_{split}.csv",
            mime="text/csv",
        )
        st.caption(
            "pred_* columns are model predictions. On 'val' the true labels are shown "
            "for comparison only — they are never model inputs."
        )

# ============================ TAB 4: SLA =====================================
with tab_sla:
    st.header("SLA monitoring")
    st.caption("Rule-based deadlines & breach statuses from the utility's response-time standards.")
    s1, s2 = st.columns(2)
    split = s1.selectbox("Split", ["val", "train"], key="sla_split")
    n = s2.slider("Rows to evaluate", 500, 20000, 5000, step=500, key="sla_n")
    ref_mode = s2.radio(
        "Reference 'now' for open-complaint status",
        ["Latest data timestamp + 60d (historical eval)", "Actual current time"],
        key="sla_now",
    )

    if st.button("Compute SLA table", type="primary"):
        df = get_split(split)
        sample = df.tail(n) if split == "train" else df.sample(n=min(n, len(df)), random_state=7)
        rules = get_sla_rules()
        with st.spinner("Resolving SLA rules per complaint..."):
            sla_df = sla_monitor.compute_sla_table(sample.reset_index(drop=True), rules=rules)
            if ref_mode.startswith("Latest"):
                now_ts = sla_df["registered_at"].max() + pd.Timedelta(days=60)
            else:
                now_ts = pd.Timestamp.now()
            sla_df["sla_status"] = sla_monitor.classify_sla_status(sla_df, now=now_ts)

        st.subheader("Match coverage")
        m1, m2 = st.columns(2)
        m1.metric("Rows with applicable rule", f"{(sla_df['sla_deadline_at'].notna()).mean() * 100:.1f}%")
        m2.metric("Ambiguous-rule rows", f"{sla_df['sla_ambiguity'].sum():,}")

        st.subheader("Status distribution")
        st.bar_chart(sla_df["sla_status"].value_counts())

        st.subheader("Complaints needing attention")
        attention = sla_df[sla_df["sla_status"].isin(
            ["overdue", "possible_breach_zone", "approaching_deadline", "resolved_after_sla"]
        )].copy()
        show = [
            "complaint_date", "complaint_time", "complaint_type", "complaint_sub_type",
            "section_name", "segment_rural_urban", "category",
            "sla_group", "sla_period_texts", "sla_deadline_at",
            "sla_strictest_deadline_at", "sla_ambiguity", "sla_status",
        ]
        show = [c for c in show if c in attention.columns]
        st.dataframe(attention[show].head(200), use_container_width=True)
        st.caption(
            "'overdue' = past the conservative (latest-candidate) deadline — actual breach. "
            "'possible_breach_zone' = past the strictest deadline but within the ambiguous "
            "rule range. 'resolved_after_sla' uses completion timestamps (historical fact)."
        )

# ============================ TAB 5: Duplicates & Outages =====================
with tab_clusters:
    st.header("Duplicate & outage-cluster detection")
    st.caption("Heuristic signals only — candidates for analyst review, not confirmed events.")

    d1, d2 = st.columns(2)
    split = d1.selectbox("Split", ["val", "test"], key="cl_split")
    n = d2.slider("Sample size", 1000, 20000, 5000, step=1000, key="cl_n")
    window = d2.slider("Duplicate window (minutes)", 15, 240, 60, step=15, key="cl_win")

    if st.button("Run cluster detection", type="primary"):
        from src import duplicate_detection, outage_detection

        df = get_split(split)
        # Chronological tail keeps densities realistic for cluster detection
        sample = df.tail(min(n, len(df))).reset_index(drop=True)

        with st.spinner("Detecting probable duplicates..."):
            cfg = duplicate_detection.DuplicateConfig(
                window_minutes=float(window), use_sub_type=("complaint_sub_type" in sample.columns)
            )
            clusters, members = duplicate_detection.detect_probable_duplicates(sample, cfg)
        st.subheader(f"Probable duplicate clusters — {len(clusters)} found")
        if len(clusters):
            st.dataframe(
                clusters.drop(columns=["member_ids", "evidence"], errors="ignore").head(50),
                use_container_width=True,
            )
            st.caption("Confidence = heuristic time-tightness + size score. Not a confirmed duplicate.")
        else:
            st.info("No probable duplicate clusters in this sample/window.")

        st.subheader("Outage-cluster candidates (No Power Supply)")
        st.caption(
            "Requires complaint type/sub-type, so run on 'val' for labeled detection; "
            "on 'test' no No-Power-Supply mask is available and the detector is skipped."
        )
        if split == "val":
            with st.spinner("Scanning hourly geo bins vs trailing baselines..."):
                ocfg = outage_detection.OutageConfig(geo_level="section_name", bin_hours=1.0)
                alerts = outage_detection.detect_outage_clusters(sample, ocfg)
            if len(alerts):
                st.dataframe(alerts.head(50), use_container_width=True)
                st.caption(
                    "Candidates where hourly No-Power-Supply count in a section exceeds "
                    "rule threshold or trailing same-hour-of-week z/MAD scores. Baselines use "
                    "only earlier data. Not confirmed outages."
                )
            else:
                st.info("No outage-cluster candidates in this sample.")
        else:
            st.warning("Test split lacks complaint_type/sub_type — outage detection needs the No Power Supply label.")

st.sidebar.markdown(
    """
### CGIS Phase 3
- `models/best_complaint_classifier.joblib`
- `models/best_office_router.joblib`
- `models/best_emergency_detector.joblib`
- `models/best_resolution_regressor.joblib`

Metrics & audits: `reports/`
"""
)
