
"""GRIDINTEL enterprise operations workspace.

Run with ``python -m streamlit run app/streamlit_app.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import inference, sla_monitor
from src.config import MODELS_DIR, REPORTS_DIR
from src.data_loader import load_test, load_train, load_val

PAGES = ["Overview", "Complaint Management", "AI Intelligence", "Outage & Emergency Monitoring", "SLA & Resolution Tracking", "Analytics & Reports"]
NAV = {"Overview": "01", "Complaint Management": "02", "AI Intelligence": "03", "Outage & Emergency Monitoring": "04", "SLA & Resolution Tracking": "05", "Analytics & Reports": "06"}

st.set_page_config(page_title="GRIDINTEL | Grievance Intelligence", layout="wide", initial_sidebar_state="expanded")

THEME = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--navy:#10243A;--blue:#2563EB;--bg:#F5F7FB;--surface:#fff;--text:#172033;--muted:#64748B;--line:#E2E8F0;--green:#16A34A;--amber:#D97706;--red:#DC2626}
html,body{font-family:Inter,system-ui,sans-serif;color:var(--text)}
.stApp{background:var(--bg)}
.main .block-container{max-width:1540px;padding-top:1.35rem;padding-bottom:2rem}
[data-testid="stSidebar"]{background:#10243A;border-right:0}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]{color:#EAF0F8}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#AFC0D2}
[data-testid="stSidebar"] [data-testid="stButton"] button{background:transparent;border:0;border-radius:8px;text-align:left;padding:.42rem .65rem;min-height:2.25rem;font-weight:500;color:#DCE6F0}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover{background:#1E3854}
[data-testid="stSidebar"] .stButton button[kind="primary"]{background:#2563EB;color:white}
.brand{font-size:20px;letter-spacing:1.5px;font-weight:800;color:white;margin:5px 0 0}.brand-sub{font-size:10px;color:#A9B9CB;margin:3px 0 20px}
.eyebrow{font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--blue);font-weight:700;margin-bottom:4px}
.page-title{font-size:28px;font-weight:700;color:var(--text);line-height:1.2;margin:0}.page-desc{color:var(--muted);font-size:13px;margin:6px 0 16px}
.metric{background:white;border:1px solid var(--line);border-radius:10px;padding:13px 15px;min-height:94px;box-shadow:0 2px 7px rgba(16,36,58,.035)}.metric-label{font-size:12px;color:var(--muted);font-weight:600}.metric-value{font-size:23px;font-weight:700;color:var(--text);margin:5px 0 1px}.metric-note{font-size:10px;color:var(--muted)}
.section-title{font-size:16px;font-weight:650;color:var(--text);margin:5px 0 7px}.status{display:inline-block;border-radius:20px;padding:4px 9px;font-size:11px;font-weight:600}.stMarkdown h2,.stMarkdown h3{color:var(--text)}
div[data-testid="stDataFrame"]{border-radius:8px} .stButton button,.stDownloadButton button{border-radius:8px;font-weight:600}
@media(max-width:800px){.page-title{font-size:24px}.metric{padding:12px;min-height:88px}.metric-value{font-size:20px}}
@media(max-width:800px){.page-title{font-size:24px}.metric{padding:12px;min-height:98px}.metric-value{font-size:21px}}
</style>
"""
st.markdown(THEME, unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading active model bundles…")
def get_models():
    return {name: inference.load_model_bundle(file) for name, file in {"complaint":"best_complaint_classifier.joblib","office":"best_office_router.joblib","emergency":"best_emergency_detector.joblib","resolution":"best_resolution_regressor.joblib"}.items()}

@st.cache_resource(show_spinner="Preparing causal complaint history index…")
def get_history_index():
    return inference._history_index()

@st.cache_data(show_spinner=False)
def get_split(name: str) -> pd.DataFrame:
    return {"train":load_train,"val":load_val,"test":load_test}[name]()

@st.cache_data(show_spinner=False)
def get_rules():
    return sla_monitor.parse_response_time_rules()

@st.cache_data(show_spinner=False)
def read_json(path: str):
    p = ROOT / path
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {}
    return {}

def metric(label, value, note="Operational data"):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def header(title, desc, context="Operational workspace"):
    st.markdown(f'<div class="eyebrow">{context}</div><h1 class="page-title">{title}</h1><div class="page-desc">{desc}</div>', unsafe_allow_html=True)

def section_heading(title, detail=None):
    st.markdown(f'<div class="section-title">{title}</div>' + (f'<div class="metric-note">{detail}</div>' if detail else ''), unsafe_allow_html=True)

def empty_state(message):
    st.info(message)

def format_chart(fig, height=260):
    # Reserve a responsive right gutter for horizontal bars with outside labels.
    has_outside_text=any(getattr(trace,"textposition",None)=="outside" for trace in fig.data)
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=12,r=62 if has_outside_text else 20,t=18,b=8),font=dict(family="Inter, Arial, sans-serif",size=11,color="#172033"),paper_bgcolor="white",plot_bgcolor="white",showlegend=True,legend=dict(font=dict(size=10),orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1),uniformtext_minsize=9,uniformtext_mode="hide")
    fig.update_xaxes(showgrid=False,zeroline=False,tickfont=dict(color="#64748B"),title_font=dict(color="#64748B"))
    fig.update_yaxes(showgrid=True,gridcolor="#E9EEF5",zeroline=False,tickfont=dict(color="#64748B"),title_font=dict(color="#64748B"))
    return fig

def render_chart(fig):
    st.plotly_chart(format_chart(fig),use_container_width=True,config={"displayModeBar":False,"responsive":True})

def render_table(frame, height=340):
    if frame is None or frame.empty:
        empty_state("No records are available for this view.")
    else:
        st.dataframe(frame,use_container_width=True,hide_index=True,height=height)

def filter_reporting_period(frame, start_date=None, end_date=None):
    """Return a copy with parsed dates and inclusive calendar-date filtering."""
    out=frame.copy()
    if "complaint_date" not in out:
        return out.iloc[0:0].copy() if start_date is not None or end_date is not None else out
    parsed=pd.to_datetime(out["complaint_date"],errors="coerce").dt.normalize()
    out["_overview_date"]=parsed
    if start_date is None and end_date is None:
        return out
    mask=parsed.notna()
    if start_date is not None: mask &= parsed>=pd.Timestamp(start_date).normalize()
    if end_date is not None: mask &= parsed<=pd.Timestamp(end_date).normalize()
    return out.loc[mask].copy()

def overview_category_counts(frame):
    if "complaint_type" not in frame:
        return pd.Series(dtype="int64",name="Complaints")
    labels=frame["complaint_type"].astype("string").str.strip()
    labels=labels.mask(labels.isna() | labels.eq(""),"Unknown")
    counts=labels.value_counts(dropna=False)
    assert int(counts.sum())==len(frame), "Every filtered complaint must map to exactly one category."
    return counts

def normalized_count_series(frame, column):
    if column not in frame:
        return pd.Series(dtype="int64",name="Complaints")
    values=frame[column].astype("string").str.strip()
    values=values.mask(values.isna() | values.eq(""),"Unknown")
    return values.value_counts(dropna=False)

def overview_kpis(frame):
    counts=overview_category_counts(frame)
    nps=sum(int(counts.get(label,0)) for label in ("No Power Supply-Individual","No Power Supply-Area"))
    emergency=int(counts.get("Emergency",0))
    if "resolution_hours" in frame:
        durations=pd.to_numeric(frame["resolution_hours"],errors="coerce")
    elif {"complaint_date","complaint_time","completion_by_date","completion_time"}.issubset(frame.columns):
        from src.preprocessing import combine_date_time
        registered=combine_date_time(frame["complaint_date"],frame["complaint_time"])
        completed=combine_date_time(frame["completion_by_date"],frame["completion_time"])
        durations=(completed-registered).dt.total_seconds()/3600.0
    else:
        durations=pd.Series(dtype=float)
    durations=durations[durations.notna() & np.isfinite(durations) & (durations>=0)]
    assert nps==sum(int(counts.get(label,0)) for label in ("No Power Supply-Individual","No Power Supply-Area"))
    return {"total":len(frame),"no_power_supply":nps,"emergency":emergency,"average_resolution":float(durations.mean()) if len(durations) else None}

def daily_complaint_counts(frame, start_date=None, end_date=None):
    if "_overview_date" in frame: dates=frame["_overview_date"].dropna()
    elif "complaint_date" in frame: dates=pd.to_datetime(frame["complaint_date"],errors="coerce").dt.normalize().dropna()
    else: return pd.DataFrame(columns=["Date","Complaints"])
    if dates.empty: return pd.DataFrame(columns=["Date","Complaints"])
    start=pd.Timestamp(start_date).normalize() if start_date is not None else dates.min()
    end=pd.Timestamp(end_date).normalize() if end_date is not None else dates.max()
    if end<start: return pd.DataFrame(columns=["Date","Complaints"])
    counts=dates.value_counts().sort_index().reindex(pd.date_range(start,end,freq="D"),fill_value=0)
    return pd.DataFrame({"Date":counts.index,"Complaints":counts.to_numpy(dtype=int)})

def recent_activity(frame, limit=12):
    cols=[("complaint_id","Complaint ID"),("complaint_date","Complaint date"),("complaint_time","Complaint time"),("complaint_type","Complaint type"),("section_name","Section"),("source","Source")]
    available=[(src,dst) for src,dst in cols if src in frame]
    if not available: return pd.DataFrame()
    out=frame.copy()
    date_col="_overview_date" if "_overview_date" in out else "complaint_date" if "complaint_date" in out else None
    if date_col:
        sort_cols=[date_col]
        if "complaint_time" in out:
            out["_overview_time"]=pd.to_timedelta(out["complaint_time"].astype("string"),errors="coerce")
            sort_cols.append("_overview_time")
        out=out.sort_values(sort_cols,ascending=False,na_position="last",kind="stable")
    out=out[[src for src,_ in available]].rename(columns=dict(available)).head(limit)
    if "Complaint date" in out:
        out["Complaint date"]=pd.to_datetime(out["Complaint date"],errors="coerce").dt.strftime("%d %b %Y")
    return out

def build_overview_metrics(filtered_df):
    """Build every Overview value from one already period-filtered dataframe."""
    frame=filtered_df
    categories=overview_category_counts(frame)
    offices=normalized_count_series(frame,"office_that_resolved_it")
    sources=normalized_count_series(frame,"source")
    kpis=overview_kpis(frame)
    daily=daily_complaint_counts(frame)
    result={**kpis,"category_counts":categories,"office_counts":offices,"source_counts":sources,
            "daily_counts":daily,"recent_activity":recent_activity(frame),
            "filtered_count":len(frame)}
    # Reconciliation invariants. Raise immediately in development rather than
    # presenting aggregates that disagree with the selected records.
    assert result["total"]==len(frame)
    assert int(categories.sum())==result["total"]
    assert result["no_power_supply"]==sum(int(categories.get(k,0)) for k in ("No Power Supply-Individual","No Power Supply-Area"))
    assert result["emergency"]==int(categories.get("Emergency",0))
    if "office_that_resolved_it" in frame: assert int(offices.sum())==result["total"]
    if "source" in frame: assert int(sources.sum())==result["total"]
    assert int(daily["Complaints"].sum())==int(frame["_overview_date"].notna().sum()) if "_overview_date" in frame else int(daily["Complaints"].sum())==result["total"]
    return result

def section_data(name="val"):
    try:
        return get_split(name), None
    except Exception as exc:
        return None, str(exc)

def chart_or_empty(data, message="No data available for this view."):
    if data is None or len(data) == 0:
        st.info(message)

def run_predictions(frame):
    return inference.run_all_predictions(frame, index=get_history_index())

INTAKE_COLUMNS=("source","complaint_date","complaint_time","circle_name","division_name","sub_division_name","section_name","segment_rural_urban","category")

def validate_batch_frame(frame):
    """Return actionable CSV validation errors without dropping any rows."""
    errors=[]
    if frame.empty: return ["The CSV contains no complaint records."]
    missing=sorted(set(INTAKE_COLUMNS)-set(frame.columns))
    if missing: errors.append("Missing required columns: " + ", ".join(missing))
    present=[c for c in INTAKE_COLUMNS if c in frame]
    for col in present:
        nulls=int(frame[col].isna().sum())
        blanks=int(frame[col].astype("string").str.strip().eq("").fillna(False).sum())
        if nulls or blanks: errors.append(f"{col}: {nulls+blanks} blank or missing value(s).")
    if "complaint_date" in frame:
        invalid=int(pd.to_datetime(frame.complaint_date,errors="coerce").isna().sum())
        if invalid: errors.append(f"complaint_date: {invalid} invalid date value(s).")
    if "complaint_time" in frame:
        parsed=pd.to_timedelta(frame.complaint_time.astype("string"),errors="coerce")
        invalid=int(parsed.isna().sum() + (parsed>=pd.Timedelta(days=1)).sum())
        if invalid: errors.append(f"complaint_time: {invalid} invalid time value(s). Use HH:MM:SS.")
    return errors

def nav_to(page):
    st.session_state["page"] = page

if "page" not in st.session_state or st.session_state.page not in PAGES:
    st.session_state.page = PAGES[0]

with st.sidebar:
    st.markdown('<div class="brand">GRIDINTEL</div><div class="brand-sub">Consumer Grievance Intelligence System</div>', unsafe_allow_html=True)
    st.caption("OPERATIONS")
    for page in PAGES:
        if st.button(f"{NAV[page]}   {page}", key=f"nav_{page}", type="primary" if st.session_state.page == page else "secondary", use_container_width=True):
            nav_to(page)
            st.rerun()
    st.markdown("<br><hr style='border-color:#29415D'>", unsafe_allow_html=True)
    st.caption("PLATFORM STATUS")
    manifest = read_json("models/model_manifest.json")
    st.markdown("**Version** · GRIDINTEL 5.0")
    st.markdown("**Models** · Manifest v" + str(manifest.get("manifest_version", "Unavailable")))
    st.markdown("**Data** · On demand")
    st.markdown("**System** · Ready")

page = st.session_state.page

if page == "Overview":
    header("GRIDINTEL — Operations Overview", "Complaint intelligence from the available historical validation records.", "OPERATIONS CONTROL CENTRE")
    d, err = section_data("val")
    if d is None:
        st.warning(f"Complaint data unavailable: {err}")
        cols=st.columns(4)
        for col,label in zip(cols,["Total complaints","No Power Supply","Emergency complaints","Average resolution"]):
            with col: metric(label,"N/A","Source data unavailable")
    else:
        dates=pd.to_datetime(d["complaint_date"],errors="coerce") if "complaint_date" in d else pd.Series(dtype="datetime64[ns]")
        valid_dates=dates.dropna()
        if len(valid_dates):
            start,end=valid_dates.min().date(),valid_dates.max().date()
            period=st.date_input("Reporting period · validation records",value=(start,end),key="overview_period")
            selected_start,selected_end=period if isinstance(period,tuple) and len(period)==2 else (start,end)
            filtered=filter_reporting_period(d,selected_start,selected_end)
            period_label=f"Selected: {selected_start:%d %b %Y} – {selected_end:%d %b %Y} · validation coverage: {start:%d %b %Y} – {end:%d %b %Y}"
        else:
            selected_start=selected_end=None
            filtered=filter_reporting_period(d)
            period_label="Date range unavailable · validation dataset"
        d=filtered
        overview=build_overview_metrics(d)
        kpis=overview
        total=kpis["total"]
        counts=overview["category_counts"]
        nps=kpis["no_power_supply"] if "complaint_type" in d else None
        emergency=kpis["emergency"] if "complaint_type" in d else None
        average=kpis["average_resolution"]
        cols=st.columns(4)
        values=[("Total complaints",f"{total:,}",period_label),("No Power Supply",f"{nps:,}" if nps is not None else "N/A","Complaint type label unavailable" if nps is None else "Historical labeled complaints"),("Emergency complaints",f"{emergency:,}" if emergency is not None else "N/A","Complaint type label unavailable" if emergency is None else "Historical labeled complaints"),("Average resolution",f"{average:.1f} h" if average is not None else "N/A","Actual duration unavailable" if average is None else "Mean actual resolution duration")]
        for col,(label,value,note) in zip(cols,values):
            with col: metric(label,value,note)
        left,right=st.columns([1.35,1])
        with left:
            section_heading("Complaint trend",period_label)
            trend=overview["daily_counts"]
            if len(trend):
                fig=px.line(trend,x="Date",y="Complaints",markers=True,labels={"Date":"Date","Complaints":"Complaints"},color_discrete_sequence=["#2563EB"],custom_data=["Date"])
                fig.update_traces(hovertemplate="Date: %{x|%d %b %Y}<br>Complaints: %{y:,}<extra></extra>")
                fig.update_xaxes(tickformat="%d %b",nticks=8,rangeslider_visible=False)
                render_chart(fig)
            else: empty_state("Complaint dates are unavailable for this reporting period.")
        with right:
            section_heading("Complaint distribution by category")
            if "complaint_type" in d:
                category_data=counts.rename_axis("Category").reset_index(name="Complaints").sort_values("Complaints").tail(12)
                category_data["Share"]=(100*category_data["Complaints"]/max(total,1)).round(1)
                fig=px.bar(category_data,x="Complaints",y="Category",orientation="h",text="Complaints",custom_data=["Share"],color_discrete_sequence=["#2864E8"])
                fig.update_traces(textposition="outside",cliponaxis=False,hovertemplate="%{y}<br>Complaints: %{x:,}<br>Share: %{customdata[0]:.1f}%<extra></extra>")
                fig.update_xaxes(title_text=None,range=[0,max(category_data["Complaints"].max()*1.18,1)])
                fig.update_yaxes(title_text=None,categoryorder="total ascending")
                render_chart(fig)
            else: empty_state("Category labels are not available in this validation split.")
        left,right=st.columns(2)
        with left:
            section_heading("Office workload")
            col="office_that_resolved_it" if "office_that_resolved_it" in d else None
            if col:
                offices=overview["office_counts"].head(8).sort_values().rename_axis("Office").reset_index(name="Complaints")
                render_chart(px.bar(offices,x="Complaints",y="Office",orientation="h",text="Complaints",color_discrete_sequence=["#142B45"]).update_traces(textposition="outside",cliponaxis=False))
            else: empty_state("Resolved office labels are unavailable in this validation split.")
        with right:
            section_heading("Complaint source")
            if "source" in d:
                sources=overview["source_counts"].sort_values().rename_axis("Source").reset_index(name="Complaints")
                render_chart(px.bar(sources,x="Complaints",y="Source",orientation="h",text="Complaints",color_discrete_sequence=["#16A6A1"]).update_traces(textposition="outside",cliponaxis=False))
            else: empty_state("Complaint source is not available in this dataset.")
        section_heading("Recent activity",period_label)
        recent=overview["recent_activity"]
        if not recent.empty: render_table(recent,height=310)
        else: empty_state("Recent complaint fields are not available in this dataset.")

elif page == "Complaint Management":
    header("Complaint Management","Register, classify and route consumer grievances using AI-powered complaint intelligence.","OPERATIONS WORKSPACE")
    single,batch=st.tabs(["Single complaint","Batch processing"])
    with single:
        st.caption("Enter information available when the complaint is registered. Predictions support staff review and do not confirm registration or dispatch.")
        with st.form("single_form"):
            section_heading("Complaint information","Required intake fields · no post-resolution information")
            one,two,three=st.columns(3)
            with one: source=st.text_input("Source / channel *", "Call Centre",placeholder="e.g. Call Centre")
            with two: segment=st.selectbox("Consumer segment *",["RURAL","URBAN"])
            with three: category=st.text_input("Tariff category *","DOM_OTH",placeholder="e.g. DOM_OTH")
            section_heading("Administrative location","Use the location reported at intake")
            one,two,three,four=st.columns(4)
            with one: circle=st.text_input("Circle *",placeholder="Enter circle")
            with two: division=st.text_input("Division *",placeholder="Enter division")
            with three: subdivision=st.text_input("Sub-division *",placeholder="Enter sub-division")
            with four: section=st.text_input("Section *",placeholder="Enter section")
            section_heading("Complaint date and time")
            one,two=st.columns(2)
            with one: date=st.date_input("Complaint date *",value=pd.Timestamp.today().date())
            with two: time=st.time_input("Complaint time *")
            predict=st.form_submit_button("Predict complaint",type="primary")
        if predict:
            required_values={"Source / channel":source,"Tariff category":category,"Circle":circle,"Division":division,"Sub-division":subdivision,"Section":section}
            missing=[name for name,value in required_values.items() if not str(value).strip()]
            if missing:
                st.error("Complete required fields: " + ", ".join(missing) + ".")
                st.stop()
            rec=pd.DataFrame([{"source":source,"complaint_date":str(date),"complaint_time":time.strftime("%H:%M:%S"),"circle_name":circle,"division_name":division,"sub_division_name":subdivision,"section_name":section,"segment_rural_urban":segment,"category":category}])
            try:
                with st.spinner("Building causal intake features and scoring…"): result=run_predictions(rec)
                st.markdown("<div class='section-title'>AI prediction summary</div>",unsafe_allow_html=True)
                st.caption("Model outputs are recommendations for staff review, not confirmed complaint outcomes.")
                cards=st.columns(4)
                predicted_type=result.get("complaint_type",[None])[0]
                type_detail="AI-generated classification"
                if result.get("complaint_type_probs") is not None:
                    probabilities=np.asarray(result["complaint_type_probs"])
                    if probabilities.ndim==2 and len(probabilities) and probabilities.shape[1]: type_detail+=f" · model probability {float(np.max(probabilities[0])):.1%}"
                office=result.get("office",[None])[0]
                emergency_prob=float(result["emergency_prob"][0]) if result.get("emergency_prob") is not None else None
                emergency_flag=bool(result["emergency_flag"][0]) if result.get("emergency_flag") is not None else None
                resolution=float(result["resolution_hours_pred"][0]) if result.get("resolution_hours_pred") is not None else None
                vals=[("Predicted category",predicted_type,type_detail),("Recommended office",office,"Predicted routing · confirm assignment"),("Emergency assessment",f"{emergency_prob:.1%}" if emergency_prob is not None else None,"Potentially urgent · human review" if emergency_flag else "Model risk score"),("Estimated resolution",f"{resolution:.1f} h" if resolution is not None else None,"Estimate, not a guaranteed deadline")]
                for col,(label,value,note) in zip(cards,vals):
                    with col: metric(label,value if value not in (None,"") else "N/A",note)
                if emergency_flag:
                    st.error("Potentially urgent: verify this complaint using established emergency-response procedures.")
                st.warning("AI-generated emergency flags are triage signals and require human verification.")
                if result.get("complaint_type_probs") is not None:
                    p=np.asarray(result["complaint_type_probs"])[0]; labels=result.get("complaint_type_labels",[])
                    if labels: st.dataframe(pd.DataFrame({"Category":labels,"Model probability":p}).sort_values("Model probability",ascending=False).head(7).style.format({"Model probability":"{:.1%}"}),use_container_width=True,hide_index=True)
                with st.expander("SLA assessment and next checks",expanded=True):
                    sla=result.get("sla")
                    if isinstance(sla,pd.DataFrame) and len(sla):
                        st.dataframe(sla,use_container_width=True,hide_index=True)
                        st.caption("SLA interpretation depends on the rule mapping. Ambiguous or unmatched rules require manual review.")
                    else: st.info("SLA rule details are unavailable or could not be resolved; manual review required.")
                    checks=[]
                    if emergency_flag: checks.append("Verify the potential emergency flag.")
                    if predicted_type: checks.append("Review the predicted complaint category.")
                    if office: checks.append("Confirm the recommended office before assignment.")
                    checks.append("Review SLA applicability before communicating a deadline.")
                    st.markdown("\n".join(f"- {item}" for item in checks))
                st.caption("The predicted office is not a confirmed assignment. Resolution duration is an estimate. Ambiguous SLA rules require manual review.")
            except Exception as exc: st.error(f"Prediction could not be completed ({type(exc).__name__}). Check the intake values and model availability, then retry.")
    with batch:
        st.caption("Upload a CSV with the accepted intake fields. Every row is validated before scoring; invalid files are not silently filtered.")
        st.code(",".join(INTAKE_COLUMNS),language=None)
        template=pd.DataFrame(columns=INTAKE_COLUMNS)
        st.download_button("Download CSV template",template.to_csv(index=False),"gridintel_intake_template.csv","text/csv")
        upload=st.file_uploader("Upload complaint CSV",type=["csv"])
        if upload:
            try:
                frame=pd.read_csv(upload)
                validation_errors=validate_batch_frame(frame)
                if validation_errors:
                    st.error("CSV validation failed. No rows were scored.")
                    for issue in validation_errors: st.write(f"- {issue}")
                else:
                    st.success(f"CSV valid · {len(frame):,} records ready for scoring.")
                    st.dataframe(frame.head(10),use_container_width=True,hide_index=True)
                    if st.button("Run batch predictions",type="primary"):
                        try:
                            progress=st.progress(0,text="Scoring records…")
                            pred=run_predictions(frame); progress.progress(100,text="Scoring complete")
                            out=frame.copy()
                            if pred.get("complaint_type") is not None: out["pred_complaint_type"]=pred["complaint_type"]
                            if pred.get("office") is not None: out["pred_office"]=pred["office"]
                            if pred.get("emergency_prob") is not None: out["pred_emergency_prob"]=pred["emergency_prob"]
                            if pred.get("emergency_flag") is not None: out["pred_emergency_flag"]=pred["emergency_flag"]
                            if pred.get("resolution_hours_pred") is not None: out["pred_resolution_hours"]=pred["resolution_hours_pred"]
                            if not {"pred_complaint_type","pred_office"}.issubset(out.columns):
                                raise RuntimeError("Required complaint or office prediction is unavailable from the active models.")
                            st.session_state["batch_results"]=out
                        except Exception as exc: st.error(f"Batch scoring failed: {type(exc).__name__}: {exc}")
            except Exception as exc: st.error(f"CSV could not be read: {type(exc).__name__}: {exc}")
        if "batch_results" in st.session_state:
            out=st.session_state.batch_results
            st.subheader("Batch prediction results")
            cards=st.columns(4)
            for col,(label,value,note) in zip(cards,[("Uploaded",len(out),"input records"),("Processed",len(out),"all validated records"),("Review",int(out.get("pred_emergency_flag",pd.Series(False,index=out.index)).fillna(False).astype(bool).sum()),"emergency flags"),("Failed",0,"no scoring failures")]):
                with col: metric(label,f"{value:,}",note)
            summary_cols=[c for c in ["pred_complaint_type","pred_office"] if c in out]
            if summary_cols:
                left,right=st.columns(2)
                with left:
                    if "pred_complaint_type" in out: st.caption("Predicted category distribution"); st.dataframe(out.pred_complaint_type.value_counts(dropna=False).rename_axis("Predicted category").reset_index(name="Records"),use_container_width=True,hide_index=True)
                with right:
                    if "pred_office" in out: st.caption("Predicted office distribution"); st.dataframe(out.pred_office.value_counts(dropna=False).rename_axis("Predicted office").reset_index(name="Records"),use_container_width=True,hide_index=True)
            st.dataframe(out,use_container_width=True,hide_index=True)
            submission=pd.DataFrame(index=out.index)
            if "complaint_id" in out: submission["complaint_id"]=out["complaint_id"]
            submission["pred_complaint_type"]=out["pred_complaint_type"]; submission["pred_office"]=out["pred_office"]
            if "pred_resolution_hours" in out: submission["pred_resolution_hours"]=out["pred_resolution_hours"]
            st.download_button("Download predictions CSV",submission.to_csv(index=False),"gridintel_predictions.csv","text/csv",type="primary")

elif page == "AI Intelligence":
    header("AI Intelligence","Validation performance and active model governance for GRIDINTEL prediction services.","MODEL GOVERNANCE")
    manifest=read_json("models/model_manifest.json")
    models=manifest.get("models",[])
    evaluation=read_json("reports/phase4/final_validation_summary.json")
    resolved={m.get("name"):m for m in models}
    validation=evaluation.get("validation_metrics",{})
    complaint=validation.get("complaint_classification",{}).get("phase4_xgboost",{})
    office=validation.get("office_routing",{}).get("phase4_lgbm_cal_promoted",{})
    emergency=validation.get("emergency_detection",{}).get("phase4_catboost_promoted",{})
    resolution=validation.get("resolution_time",{}).get("phase4_audited_on_corrected_features",{})
    st.caption("Chronological validation · 01 Dec 2025–31 Jan 2026 · 91,685 records. These are offline evaluation results, not live service metrics.")
    section_heading("AI performance overview")
    groups=[("Complaint classification",[("Macro-F1",complaint.get("macro_f1")),("Accuracy",complaint.get("accuracy")),("Emergency recall",None)]),("Office routing",[("Macro-F1",office.get("macro_f1")),("Accuracy",office.get("accuracy"))]),("Emergency detection",[("Precision",emergency.get("precision")),("Recall",emergency.get("recall")),("F1-score",emergency.get("f1")),("PR-AUC",emergency.get("pr_auc"))]),("Resolution-time prediction",[("MAE (hours)",resolution.get("mae_hours")),("Median AE (hours)",resolution.get("median_ae_hours")),("R²",resolution.get("r2"))])]
    for title,items in groups:
        st.markdown(f"**{title}**")
        cols=st.columns(len(items))
        for col,(label,value) in zip(cols,items):
            with col: metric(label,f"{value:.3f}" if isinstance(value,(int,float)) else "N/A","Chronological validation")
    st.caption("Macro-F1 weights each class equally, making it useful when complaint categories have very different record counts.")
    section_heading("Model comparison","Published Phase 2 and Phase 4 validation results · same chronological validation split")
    comparison=pd.DataFrame([
        {"Task":"Complaint classification","Model":"Phase 2 CatBoost","Macro-F1":0.4611,"Accuracy":0.6777},
        {"Task":"Complaint classification","Model":"Phase 4 XGBoost · promoted","Macro-F1":0.4525,"Accuracy":0.6896},
        {"Task":"Office routing","Model":"Phase 2 LightGBM calibrated","Macro-F1":0.7545,"Accuracy":0.9861},
        {"Task":"Office routing","Model":"Phase 4 LightGBM calibrated · promoted","Macro-F1":0.7445,"Accuracy":0.9849},
    ])
    fig=px.bar(comparison,x="Task",y="Macro-F1",color="Model",barmode="group",color_discrete_sequence=["#94A3B8","#2864E8"])
    render_chart(fig)
    st.caption("Phase 4 did not improve macro-F1 over the listed Phase 2 comparator for these tasks; promoted models reflect the validated deployment choice, not a claim of metric improvement.")
    section_heading("Feature importance")
    st.info("No active-model feature-importance report or SHAP output is available in the validated artifacts. Feature importance and causal effects are not inferred from model probabilities.")
    section_heading("Explainable AI")
    st.info("The inference interface exposes class probabilities for complaint and office predictions, but does not provide validated per-record feature contributions. Individual explanations are unavailable.")
    st.warning("Emergency detection is a human-review signal. It is not suitable for autonomous emergency triage.")
    section_heading("Model information")
    if models:
        rows=[]
        for item in models:
            rows.append({"Model":item.get("name","Unavailable"),"Version":item.get("version","Unavailable"),"Algorithm":item.get("algorithm","Unavailable"),"Status":item.get("promotion_status","Unavailable"),"Artifact present":"Yes" if item.get("filename") and (ROOT/item["filename"]).exists() else "No"})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        for item in models:
            with st.expander(f"Technical details · {item.get('name','model')}"):
                st.markdown(f"**Feature configuration:** {item.get('feature_config','Not recorded')}  \n**Target:** {item.get('target_variable','Not recorded')}  \n**Training details:** Not recorded in the manifest.")
    else: empty_state("The model manifest is unavailable.")
    st.caption(f"Manifest version {manifest.get('manifest_version','Unavailable')} · generated {manifest.get('generated_at','date unavailable')}")

elif page == "Outage & Emergency Monitoring":
    header("Outage & Emergency Monitoring","Investigate historical outage-cluster candidates and model-generated emergency triage signals.","CONTROL ROOM · HISTORICAL VALIDATION DATA")
    d,err=section_data("val")
    st.warning("AI-generated emergency flags are triage signals and require human verification. Historical validation records and candidate clusters are not live operational alerts.")
    if d is None: st.warning(f"Monitoring data unavailable: {err}")
    else:
        dates=pd.to_datetime(d.get("complaint_date"),errors="coerce")
        valid=dates.dropna()
        if len(valid):
            lo,hi=valid.min().date(),valid.max().date()
            selected=st.date_input("Reporting period · validation records",value=(lo,hi),key="monitor_period")
            start,end=selected if isinstance(selected,tuple) and len(selected)==2 else (lo,hi)
            frame=filter_reporting_period(d,start,end)
        else: start=end=None; frame=d.iloc[0:0].copy()
        section_heading("Outage-cluster candidates","Unsupervised No Power Supply volume anomalies · candidates only, never confirmed outages")
        controls=st.columns(3)
        with controls[0]: n2=st.slider("Chronological validation records",1000,20000,5000,step=1000,key="out_n")
        with controls[1]: level=st.selectbox("Administrative level",["section_name","sub_division_name","division_name"],key="out_level")
        with controls[2]: st.caption("Method: hourly counts, minimum count threshold, strictly-past same-hour-of-week z-score and robust MAD.")
        if st.button("Detect outage candidates",type="primary"):
            try:
                from src.outage_detection import OutageConfig,detect_outage_clusters
                sample=frame.tail(min(n2,len(frame))).reset_index(drop=True)
                st.session_state["outage_results"]=detect_outage_clusters(sample,OutageConfig(geo_level=level))
                st.session_state["outage_scope"]=(str(start),str(end),level)
            except Exception as exc: st.error(f"Outage detection failed ({type(exc).__name__}). Review the selected data and retry.")
        found=st.session_state.get("outage_results")
        if found is None: found=pd.DataFrame()
        if st.session_state.get("outage_scope")!=(str(start),str(end),level): found=pd.DataFrame()
        if len(found):
            found=found.copy(); found["Detection time"]=pd.to_datetime(found["bin_start"],errors="coerce"); found=found[found["Detection time"].between(pd.Timestamp(start),pd.Timestamp(end)+pd.Timedelta(days=1)-pd.Timedelta(nanoseconds=1))] if start else found.iloc[0:0]
            found["Area"]=found["geo_value"].fillna("Unknown"); found["Method"]=found.apply(lambda r:", ".join(name for name,key in [("Rule threshold","rule_threshold_hit"),("Z-score","z_score_hit"),("MAD","mad_hit")] if bool(r.get(key,False))),axis=1)
        location_options=sorted(found["Area"].unique()) if len(found) else []
        selected_areas=st.multiselect("Administrative area",location_options,default=location_options,key="out_areas")
        if len(found) and selected_areas: found=found[found.Area.isin(selected_areas)]
        c1,c2,c3=st.columns(3)
        with c1: metric("Candidate clusters",f"{len(found):,}","Selected period · historical validation")
        with c2: metric("Affected areas",f"{found.Area.nunique():,}" if len(found) else "0","Administrative locations")
        with c3: metric("Associated complaints",f"{int(found.no_power_supply_count.sum()):,}" if len(found) else "0","No Power Supply records in candidate bins")
        if len(found):
            show=found.rename(columns={"Detection time":"Detection time","geo_level":"Administrative level","no_power_supply_count":"Complaints","confidence":"Heuristic confidence","bin_end":"Window end"})
            st.dataframe(show[[c for c in ["Detection time","Administrative level","Area","Complaints","Method","Heuristic confidence","Window end"] if c in show]].sort_values("Detection time",ascending=False),use_container_width=True,hide_index=True)
            with st.expander("Inspect candidate details"): st.dataframe(found,use_container_width=True,hide_index=True)
            trend=found.assign(day=found["Detection time"].dt.normalize()).groupby("day").size().reindex(pd.date_range(pd.Timestamp(start),pd.Timestamp(end),freq="D"),fill_value=0).rename("Candidate clusters").rename_axis("Date").reset_index()
            fig=px.line(trend,x="Date",y="Candidate clusters",markers=True,color_discrete_sequence=["#2864E8"]); fig.update_xaxes(tickformat="%d %b",title_text=None); fig.update_yaxes(title_text=None); render_chart(fig)
        else: empty_state("No outage-cluster candidates match this period and administrative filter. Run detection to refresh candidates.")
        st.caption("No geographic coordinates are available in these records. The monitoring view uses administrative locations; it does not infer map positions.")
        section_heading("Emergency complaint monitoring","Scores are generated on request from the active detector")
        ec=st.columns(3)
        with ec[0]: en=st.slider("Validation records to score",10,500,100,key="em_n")
        with ec[1]: st.caption(f"Selected reporting range: {start} – {end}" if start else "No valid dates")
        with ec[2]: st.caption("Predicted threshold is returned by the active model; it is not changed here.")
        if st.button("Score emergency risk",type="primary"):
            try:
                sample=frame.tail(min(en,len(frame))).reset_index(drop=True)
                result=run_predictions(sample)
                alerts=sample.copy()
                alerts["risk_score"]=result.get("emergency_prob",np.full(len(sample),np.nan))
                alerts["review_required"]=result.get("emergency_flag",pd.Series(False,index=sample.index))
                alerts["threshold"]=result.get("emergency_threshold",np.nan)
                st.session_state["emergency_results"]=alerts; st.session_state["emergency_scope"]=(str(start),str(end))
            except Exception as exc: st.error(f"Emergency scoring failed ({type(exc).__name__}). Check model availability and retry.")
        alerts=st.session_state.get("emergency_results")
        if alerts is not None and st.session_state.get("emergency_scope")== (str(start),str(end)):
            alerts=alerts.copy(); alerts["risk_score"]=pd.to_numeric(alerts["risk_score"],errors="coerce"); alerts=alerts[alerts.risk_score.notna()]
            flagged=alerts[alerts.review_required.astype(bool)].sort_values("risk_score",ascending=False)
            ec=st.columns(3)
            with ec[0]: metric("Scored complaints",f"{len(alerts):,}","Selected historical validation sample")
            with ec[1]: metric("Potentially urgent flags",f"{len(flagged):,}","Human review required")
            with ec[2]: metric("Model threshold",f"{alerts.threshold.dropna().iloc[0]:.3f}" if alerts.threshold.notna().any() else "N/A","Returned by active detector")
            if len(alerts):
                fig=px.histogram(alerts,x="risk_score",nbins=20,color_discrete_sequence=["#DC4C4C"]); fig.update_xaxes(title_text="Emergency risk score"); fig.update_yaxes(title_text="Complaints"); render_chart(fig)
            cols=[c for c in ["complaint_id","complaint_date","complaint_time","circle_name","division_name","sub_division_name","section_name","risk_score","threshold","review_required"] if c in alerts]
            st.dataframe(flagged[cols].head(200),use_container_width=True,hide_index=True)
        else: empty_state("No emergency scoring results for this reporting period. Run scoring to review historical model signals.")

elif page == "SLA & Resolution Tracking":
    header("SLA & Resolution Tracking","Review rule-based service outcomes and actual resolution duration separately from model estimates.","SERVICE PERFORMANCE")
    d,err=section_data("val")
    if d is None: st.warning(f"SLA data unavailable: {err}")
    else:
        valid_dates=pd.to_datetime(d.complaint_date,errors="coerce").dropna()
        if len(valid_dates):
            min_date,max_date=valid_dates.min().date(),valid_dates.max().date()
            selected=st.date_input("Reporting period · validation dataset",value=(min_date,max_date),key="sla_period")
            start,end=selected if isinstance(selected,tuple) and len(selected)==2 else (min_date,max_date)
            date_values=pd.to_datetime(d.complaint_date,errors="coerce").dt.normalize()
            frame=d.loc[date_values.between(pd.Timestamp(start),pd.Timestamp(end))].copy()
        else: frame=d.iloc[0:0].copy(); start=end=None
        filter_cols=st.columns(4)
        options={"complaint_type":"Complaint category","circle_name":"Circle","division_name":"Division","sub_division_name":"Sub-division"}
        selected_filters={}
        for col,(field,label) in zip(filter_cols,options.items()):
            with col:
                values=sorted(frame[field].fillna("Unknown").astype(str).unique()) if field in frame else []
                selected_filters[field]=st.multiselect(label,values,key=f"sla_filter_{field}")
        for field,values in selected_filters.items():
            if values: frame=frame[frame[field].fillna("Unknown").astype(str).isin(values)]
        a,b=st.columns(2)
        with a: count=st.slider("Maximum records to evaluate",100,10000,5000,step=100)
        with b: now_mode=st.selectbox("Open-case reference time",["Latest selected record + 60 days (historical evaluation)","Current time"])
        st.caption("SLA states: resolved within deadline = compliant; resolved after deadline = confirmed breach; overdue = open past conservative deadline; possible breach zone = rule ambiguity; no applicable rule = manual review. Working-day rules skip Sundays; public-holiday calendars are not available.")
        if st.button("Compute SLA status",type="primary"):
            try:
                table=sla_monitor.compute_sla_table(frame.tail(min(count,len(frame))).reset_index(drop=True),rules=get_rules())
                now=table.registered_at.max()+pd.Timedelta(days=60) if now_mode.startswith("Historical") else pd.Timestamp.now()
                table["sla_status"]=sla_monitor.classify_sla_status(table,now=now)
                st.session_state["sla_results"]=table
                st.session_state["sla_scope"]=(str(start),str(end),tuple((key,tuple(values)) for key,values in selected_filters.items()),int(count),now_mode)
            except Exception as exc: st.error(f"SLA calculation failed: {type(exc).__name__}: {exc}")
        current_sla_scope=(str(start),str(end),tuple((key,tuple(values)) for key,values in selected_filters.items()),int(count),now_mode)
        table=st.session_state.get("sla_results") if st.session_state.get("sla_scope")==current_sla_scope else None
        if table is not None:
            status=table.sla_status.astype(str)
            mapping={"resolved_within_sla":"SLA compliant","resolved_after_sla":"Confirmed breach","overdue":"Open · overdue","possible_breach_zone":"Ambiguous · possible breach zone","approaching_deadline":"Open · approaching deadline","on_track":"Open · on track","no_applicable_rule":"Unmatched · manual review"}
            display=status.map(lambda x:mapping.get(x,x.replace("_"," ").title()))
            counts=display.value_counts()
            compliant=int((status=="resolved_within_sla").sum()); breached=int((status=="resolved_after_sla").sum()); ambiguous=int((status=="possible_breach_zone").sum()); unmatched=int((status=="no_applicable_rule").sum())
            actual=(pd.to_numeric(table.get("resolution_hours"),errors="coerce") if "resolution_hours" in table else (table.completed_at-table.registered_at).dt.total_seconds()/3600)
            eligible=actual.notna() & np.isfinite(actual) & (actual>=0)
            actual=actual[eligible]
            k=st.columns(5)
            for col,(label,value,note) in zip(k,[("Complaints",len(table),"Filtered evaluation rows"),("SLA compliant",compliant,"Resolved within deadline"),("Confirmed breaches",breached,"Resolved after deadline"),("Ambiguous / unmatched",ambiguous+unmatched,"Manual review · excluded from rates"),("Mean actual resolution",f"{actual.mean():.1f} h ({len(actual):,} records)" if len(actual) else "Not available","Completed records only")]):
                with col: metric(label,f"{value:,}" if isinstance(value,(int,np.integer)) else str(value),note)
            st.caption("Compliance and breach percentages use resolved records with an applicable rule as denominator; ambiguous/unmatched and open cases are excluded.")
            denom=compliant+breached
            st.write(f"SLA compliance: **{compliant/denom:.1%}** · Confirmed breach: **{breached/denom:.1%}** · denominator **{denom:,} resolved, unambiguous records**" if denom else "SLA rates unavailable: no resolved records with an unambiguous applicable rule.")
            chart=display.value_counts().rename_axis("SLA outcome").reset_index(name="Complaints")
            render_chart(px.bar(chart,x="Complaints",y="SLA outcome",orientation="h",text="Complaints",color_discrete_sequence=["#2864E8"]).update_traces(textposition="outside",cliponaxis=False))
            st.subheader("Actual resolution time")
            if len(actual):
                left,right=st.columns(2)
                with left: render_chart(px.histogram(x=actual.clip(upper=actual.quantile(.99)),nbins=30,labels={"x":"Actual hours (display capped at p99)","y":"Complaints"},color_discrete_sequence=["#16A6A1"]))
                with right:
                    cat_col="complaint_type" if "complaint_type" in table else None
                    if cat_col:
                        by=table.assign(_hours=actual.reindex(table.index)).dropna(subset=["_hours"]).groupby(cat_col)._hours.median().sort_values().tail(10).rename("Median actual hours").rename_axis("Category").reset_index()
                        render_chart(px.bar(by,x="Median actual hours",y="Category",orientation="h",color_discrete_sequence=["#142B45"]))
                    else: empty_state("Category labels unavailable for grouped actual duration.")
            else: empty_state("No valid completed complaint durations are available in the filtered records.")
            table["sla_display_status"]=display
            attention=table[table.sla_status.isin(["overdue","possible_breach_zone","approaching_deadline","resolved_after_sla","no_applicable_rule"])].copy()
            with st.expander(f"Attention queue · {len(attention):,} records",expanded=True):
                fields=["complaint_id","complaint_date","complaint_time","complaint_type","circle_name","division_name","sub_division_name","section_name","complaint_status","sla_match_status","sla_rule_ids","sla_period_texts","sla_deadline_at","sla_status","sla_notes"]
                show=[c for c in fields if c in attention]
                if len(attention): st.dataframe(attention[show],use_container_width=True,hide_index=True)
                else: empty_state("No complaints in the attention queue for these filters.")
            with st.expander(f"Ambiguous and unmatched cases · {ambiguous+unmatched:,}"):
                manual=table[table.sla_status.isin(["possible_breach_zone","no_applicable_rule"])].copy()
                if len(manual): st.dataframe(manual[[c for c in fields if c in manual]],use_container_width=True,hide_index=True)
                else: empty_state("No ambiguous or unmatched cases in the filtered evaluation.")
            st.download_button("Download filtered SLA results",table.to_csv(index=False),"gridintel_sla_results.csv","text/csv")
        else: empty_state("Compute SLA results to review rule-based outcomes and resolution performance.")

elif page == "Analytics & Reports":
    header("Analytics & Reports","Explore historical complaint demand, service outcomes and administrative workload.","ANALYTICS WORKSPACE · VALIDATION DATA")
    d,err=section_data("val")
    if d is None: st.warning(f"Analytics data unavailable: {err}")
    else:
        valid=pd.to_datetime(d.complaint_date,errors="coerce").dropna()
        lo,hi=valid.min().date(),valid.max().date()
        dr=st.date_input("Reporting period · validation dataset",value=(lo,hi),key="analytics_period")
        start,end=dr if isinstance(dr,tuple) and len(dr)==2 else (lo,hi)
        dates=pd.to_datetime(d.complaint_date,errors="coerce").dt.normalize()
        view=d.loc[dates.between(pd.Timestamp(start),pd.Timestamp(end))].copy()
        cat_col="complaint_type" if "complaint_type" in view else None
        fs=st.columns(4)
        filters={"complaint_type":"Complaint category","source":"Source","circle_name":"Circle","division_name":"Division"}
        selected={}
        for col,(field,label) in zip(fs,filters.items()):
            with col:
                values=sorted(view[field].fillna("Unknown").astype(str).unique()) if field in view else []
                selected[field]=st.multiselect(label,values,key=f"analytics_{field}")
        for field,values in selected.items():
            if values: view=view[view[field].fillna("Unknown").astype(str).isin(values)]
        st.caption(f"Filtered historical validation records: {len(view):,} · selected {start} through {end} · not live operational statistics")
        section_heading("Demand and service analysis")
        left,right=st.columns(2)
        with left:
            section_heading("Monthly complaint trend")
            trend=pd.to_datetime(view.complaint_date,errors="coerce").dropna().dt.to_period("M").astype(str).value_counts().sort_index()
            if len(trend): render_chart(px.line(x=trend.index,y=trend.values,markers=True,labels={"x":"Month","y":"Complaints"},color_discrete_sequence=["#2864E8"]))
            else: empty_state("No dated complaints match these filters.")
        with right:
            section_heading("Category comparison")
            if cat_col:
                counts=overview_category_counts(view).sort_values().rename_axis("Category").reset_index(name="Complaints")
                render_chart(px.bar(counts,x="Complaints",y="Category",orientation="h",color_discrete_sequence=["#142B45"]))
            else: empty_state("Complaint category labels unavailable.")
        left,right=st.columns(2)
        with left:
            section_heading("Administrative-area demand · top 12 sections")
            if "section_name" in view:
                area=normalized_count_series(view,"section_name").head(12).sort_values().rename_axis("Section").reset_index(name="Complaints")
                render_chart(px.bar(area,x="Complaints",y="Section",orientation="h",color_discrete_sequence=["#16A6A1"]))
            else: empty_state("Section information unavailable.")
        with right:
            section_heading("Resolved office workload")
            if "office_that_resolved_it" in view:
                offices=normalized_count_series(view,"office_that_resolved_it").sort_values().rename_axis("Office").reset_index(name="Complaints")
                render_chart(px.bar(offices,x="Complaints",y="Office",orientation="h",color_discrete_sequence=["#2864E8"]))
            else: empty_state("Resolved office labels unavailable in this data split.")
        section_heading("Historical resolution analysis")
        if {"complaint_date","complaint_time","completion_by_date","completion_time"}.issubset(view):
            from src.preprocessing import combine_date_time
            registered=combine_date_time(view.complaint_date,view.complaint_time)
            completed=combine_date_time(view.completion_by_date,view.completion_time)
            hours=(completed-registered).dt.total_seconds()/3600
            hours=hours[hours.notna() & np.isfinite(hours) & (hours>=0)]
            if len(hours): st.caption(f"Actual completed cases only · {len(hours):,} valid durations · mean {hours.mean():.1f} hours · median {hours.median():.1f} hours"); render_chart(px.histogram(x=hours.clip(upper=hours.quantile(.99)),nbins=35,labels={"x":"Actual hours (display capped at p99)","y":"Complaints"},color_discrete_sequence=["#159D9A"]))
            else: empty_state("No valid completed complaint durations match these filters.")
        else: empty_state("Completion timestamp fields are unavailable; actual resolution time cannot be computed.")
        st.download_button("Download filtered validation records",view.to_csv(index=False),"gridintel_analytics.csv","text/csv")
