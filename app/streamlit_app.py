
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
:root{--navy:#142B49;--blue:#2878D0;--bg:#F4F7FB;--surface:#fff;--text:#27364A;--muted:#738196;--line:#E5EAF1;--green:#16845B;--amber:#D99A24;--red:#D94B4B}
html,body,[class*="css"]{font-family:Inter,system-ui,sans-serif;color:var(--text)}
.stApp{background:var(--bg)}
[data-testid="stSidebar"]{background:#102640;border-right:0}
[data-testid="stSidebar"] *{color:#EAF0F8}
[data-testid="stSidebar"] [data-testid="stButton"] button{background:transparent;border:0;border-radius:9px;text-align:left;padding:.65rem .8rem;font-weight:500}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover{background:#203B5B}
[data-testid="stSidebar"] .stButton button[kind="primary"]{background:#2878D0;color:white}
.brand{font-size:22px;letter-spacing:1.7px;font-weight:800;color:white;margin:8px 0 0}.brand-sub{font-size:11px;color:#A9B9CB;margin:3px 0 24px}
.eyebrow{font-size:11px;text-transform:uppercase;letter-spacing:1.25px;color:var(--blue);font-weight:700;margin-bottom:5px}
.page-title{font-size:29px;font-weight:700;color:var(--navy);line-height:1.2;margin:0}.page-desc{color:var(--muted);font-size:13px;margin:7px 0 20px}
.metric{background:white;border:1px solid var(--line);border-radius:10px;padding:16px 17px;min-height:112px;box-shadow:0 2px 8px rgba(20,43,73,.035)}.metric-label{font-size:12px;color:var(--muted);font-weight:600}.metric-value{font-size:26px;font-weight:700;color:var(--navy);margin:7px 0 2px}.metric-note{font-size:11px;color:var(--muted)}
.panel{background:white;border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:8px 0 14px}.status{display:inline-block;border-radius:20px;padding:4px 9px;font-size:11px;font-weight:600}.stMarkdown h2,.stMarkdown h3{color:var(--navy)}
div[data-testid="stDataFrame"]{border-radius:8px} .stButton button,.stDownloadButton button{border-radius:8px;font-weight:600}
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
    header("Operations overview", "A current view of complaint demand, model readiness and response operations.", "COMMAND CENTRE")
    d, err = section_data("val")
    if d is None:
        st.warning(f"Complaint data unavailable: {err}")
        for label in ["Total complaints","Pending complaints","Emergency alerts requiring review","Confirmed SLA breaches","Active outage clusters"]:
            metric(label,"N/A","Source data unavailable")
    else:
        total = len(d)
        pending = (d["complaint_status"].astype(str).str.lower().str.contains("pending|open",na=False).sum() if "complaint_status" in d else None)
        recent = d.sort_values("complaint_date",ascending=False).head(12000)
        a,b,c,e,f = st.columns(5)
        with a: metric("Total complaints",f"{total:,}","Validation records")
        with b: metric("Pending complaints",f"{pending:,}" if pending is not None else "N/A","Status field unavailable" if pending is None else "Open or pending status")
        with c: metric("Emergency alerts requiring review","N/A","Run emergency scoring on intake records")
        with e: metric("Confirmed SLA breaches","N/A","Requires current operational status data")
        with f: metric("Active outage clusters","N/A","Candidate detection runs on demand")
        left,right=st.columns([1.5,1])
        with left:
            st.subheader("Complaint volume over time")
            ts=pd.to_datetime(d["complaint_date"],errors="coerce").dropna().dt.to_period("M").astype(str).value_counts().sort_index()
            if len(ts): st.plotly_chart(px.line(x=ts.index,y=ts.values,markers=True,labels={"x":"Month","y":"Complaints"}),use_container_width=True)
            else: chart_or_empty(None)
        with right:
            st.subheader("Complaint categories")
            if "complaint_type" in d:
                counts=d.complaint_type.fillna("Unknown").value_counts().head(8).rename_axis("Category").reset_index(name="Complaints")
                st.plotly_chart(px.bar(counts,x="Complaints",y="Category",orientation="h",color_discrete_sequence=["#2878D0"]),use_container_width=True)
            else: chart_or_empty(None,"Category labels are not available in this intake dataset.")
        left,right=st.columns(2)
        with left:
            st.subheader("Office workload")
            col="office_that_resolved_it" if "office_that_resolved_it" in d else None
            if col: st.plotly_chart(px.bar(d[col].fillna("Unknown").value_counts().head(10).rename_axis("Office").reset_index(name="Complaints"),x="Office",y="Complaints",color_discrete_sequence=["#142B49"]),use_container_width=True)
            else: chart_or_empty(None,"Office labels are unavailable in this data split.")
        with right:
            st.subheader("Complaint source")
            if "source" in d: st.plotly_chart(px.pie(d,names="source",hole=.58),use_container_width=True)
            else: chart_or_empty(None)
        st.subheader("Recent complaints")
        cols=[x for x in ["complaint_id","complaint_type","section_name","category","complaint_date","complaint_status"] if x in recent]
        if cols: st.dataframe(recent[cols].head(12),use_container_width=True,hide_index=True)
        else: chart_or_empty(None,"Complaint identifiers are not present in this dataset.")
        if st.button("View complaint workspace",type="primary"): nav_to("Complaint Management"); st.rerun()

elif page == "Complaint Management":
    header("Complaint management","Score an individual intake or process a CSV using the validated inference pipeline.","OPERATIONS")
    single,batch=st.tabs(["Single complaint","Batch processing"])
    with single:
        st.caption("Provide intake-time information only. Emergency scores are triage signals and require human review.")
        with st.form("single_form"):
            one,two,three=st.columns(3)
            with one:
                source=st.text_input("Source / channel", "Call Centre")
                segment=st.selectbox("Consumer segment",["RURAL","URBAN"])
                category=st.text_input("Tariff category","DOM_OTH")
            with two:
                circle=st.text_input("Circle")
                division=st.text_input("Division")
                subdivision=st.text_input("Sub-division")
            with three:
                section=st.text_input("Section")
                date=st.date_input("Complaint date",value=pd.Timestamp.today().date())
                time=st.time_input("Complaint time")
            predict=st.form_submit_button("Predict complaint",type="primary")
        if predict:
            rec=pd.DataFrame([{"source":source,"complaint_date":str(date),"complaint_time":time.strftime("%H:%M:%S"),"circle_name":circle,"division_name":division,"sub_division_name":subdivision,"section_name":section,"segment_rural_urban":segment,"category":category}])
            try:
                with st.spinner("Building causal intake features and scoring…"): result=run_predictions(rec)
                st.subheader("Prediction summary")
                cards=st.columns(4)
                vals=[("Complaint category",result.get("complaint_type",[None])[0]),("Recommended office",result.get("office",[None])[0]),("Emergency risk",f"{float(result['emergency_prob'][0]):.1%} · review required" if result.get("emergency_prob") is not None else None),("Estimated resolution",f"{float(result['resolution_hours_pred'][0]):.1f} hours" if result.get("resolution_hours_pred") is not None else None)]
                for col,(label,value) in zip(cards,vals):
                    with col: metric(label,value if value not in (None,"") else "N/A","Model output; review before action" if label=="Emergency risk" else "Model output")
                if result.get("complaint_type_probs") is not None:
                    st.caption("Classification probabilities are model estimates.")
                    p=np.asarray(result["complaint_type_probs"])[0]; labels=result.get("complaint_type_labels",[])
                    if labels: st.dataframe(pd.DataFrame({"Category":labels,"Probability":p}).sort_values("Probability",ascending=False).head(7),use_container_width=True,hide_index=True)
                st.info("SLA interpretation needs a resolved rule mapping. Duplicate and outage association needs the relevant historical detection run.")
            except Exception as exc: st.error(f"Prediction could not be completed: {type(exc).__name__}: {exc}")
    with batch:
        upload=st.file_uploader("Upload complaint CSV",type=["csv"])
        if upload:
            try:
                frame=pd.read_csv(upload)
                required={"source","complaint_date","complaint_time","circle_name","division_name","sub_division_name","section_name","segment_rural_urban","category"}
                missing=sorted(required-set(frame.columns))
                if missing: st.error("Required intake columns missing: "+", ".join(missing))
                elif frame.empty: st.warning("The uploaded file contains no records.")
                else:
                    st.write(f"Validated {len(frame):,} intake rows"); st.dataframe(frame.head(10),use_container_width=True,hide_index=True)
                    if st.button("Run batch predictions",type="primary"):
                        try:
                            progress=st.progress(0,text="Scoring records…")
                            pred=run_predictions(frame); progress.progress(100,text="Scoring complete")
                            out=frame.copy()
                            out["pred_complaint_type"]=pred.get("complaint_type")
                            out["pred_office"]=pred.get("office")
                            if pred.get("resolution_hours_pred") is not None: out["pred_resolution_hours"]=pred["resolution_hours_pred"]
                            st.session_state["batch_results"]=out
                        except Exception as exc: st.error(f"Batch scoring failed: {type(exc).__name__}: {exc}")
            except Exception as exc: st.error(f"CSV could not be read: {type(exc).__name__}: {exc}")
        if "batch_results" in st.session_state:
            out=st.session_state.batch_results
            st.subheader("Scored results"); st.dataframe(out,use_container_width=True,hide_index=True)
            submission=pd.DataFrame(index=out.index)
            if "complaint_id" in out: submission["complaint_id"]=out["complaint_id"]
            submission["pred_complaint_type"]=out["pred_complaint_type"]; submission["pred_office"]=out["pred_office"]
            if "pred_resolution_hours" in out: submission["pred_resolution_hours"]=out["pred_resolution_hours"]
            st.download_button("Download predictions CSV",submission.to_csv(index=False),"gridintel_predictions.csv","text/csv",type="primary")

elif page == "AI Intelligence":
    header("AI intelligence","Validated model performance, promoted artifacts and inference capabilities.","MODEL GOVERNANCE")
    manifest=read_json("models/model_manifest.json")
    models=manifest.get("models",[])
    if models:
        st.subheader("Active model registry")
        view=[]
        for item in models:
            view.append({"Model":item.get("name"),"Version":item.get("version","—"),"Algorithm":item.get("algorithm","—"),"Artifact":Path(item.get("filename","")).name or "—","Status":item.get("promotion_status","—"),"Metrics":json.dumps(item.get("evaluation_metrics",item.get("evaluation_metrics_on_corrected_features",{})),sort_keys=True)})
        st.dataframe(pd.DataFrame(view),use_container_width=True,hide_index=True)
        for item in models:
            with st.expander(item.get("name","Model")):
                st.json(item)
    else: st.info("Model manifest is unavailable.")
    left,right=st.columns(2)
    with left:
        st.subheader("Complaint classification")
        model=next((m for m in models if m.get("name")=="complaint_type_classifier"),{})
        st.write("Macro-F1:",model.get("evaluation_metrics",{}).get("macro_f1","N/A")," · Accuracy:",model.get("evaluation_metrics",{}).get("accuracy","N/A"))
        cm=next((p for p in ["reports/plots/cm_p2_complaint_xgboost__v3_past_volume__tempered_sqrt.png"] if (ROOT/p).exists()),None)
        if cm: st.image(str(ROOT/cm),caption="Chronological validation confusion matrix")
        else: st.info("Confusion matrix image unavailable.")
    with right:
        st.subheader("Office routing")
        model=next((m for m in models if m.get("name")=="office_router"),{})
        st.write("Macro-F1:",model.get("evaluation_metrics",{}).get("macro_f1","N/A")," · Accuracy:",model.get("evaluation_metrics",{}).get("accuracy","N/A"))
        cm=next((p for p in ["reports/plots/cm_p2_office_office_direct_lightgbm_cal__v3_past_volume__direct_tail_cal.png"] if (ROOT/p).exists()),None)
        if cm: st.image(str(ROOT/cm),caption="Chronological validation confusion matrix")
        else: st.info("Confusion matrix image unavailable.")
    st.subheader("Emergency detection · human review required")
    em=next((m for m in models if m.get("name")=="emergency_detector"),{}).get("evaluation_metrics",{})
    cols=st.columns(5)
    for col,key in zip(cols,["threshold","precision","recall","f1","pr_auc"]):
        with col: metric(key.replace("_"," ").title(),em.get(key,"N/A"),"Chronological validation")
    st.warning("Emergency scores are triage recommendations. They must be reviewed by an operator and must not drive autonomous safety decisions.")
    st.subheader("Explainability")
    st.info("The current inference interface exposes class probabilities where supported. This repository does not provide validated SHAP explanations for active model bundles, so feature contributions are unavailable.")

elif page == "Outage & Emergency Monitoring":
    header("Outage & emergency monitoring","Review emergency triage signals and inspect outage cluster candidates from labeled records.","CONTROL ROOM")
    d,err=section_data("val")
    if d is None: st.warning(f"Monitoring data unavailable: {err}")
    else:
        c1,c2=st.columns(2)
        with c1:
            st.subheader("Emergency monitoring")
            st.info("Emergency results are model triage signals and require human review.")
            n=st.slider("Validation rows to score",10,500,100,key="em_n")
            if st.button("Score emergency risk",type="primary"):
                try:
                    result=run_predictions(d.tail(n).reset_index(drop=True))
                    alerts=d.tail(n).reset_index(drop=True).copy()
                    alerts["risk_score"]=result["emergency_prob"]; alerts["review_required"]=result["emergency_flag"]
                    st.session_state["emergency_results"]=alerts
                except Exception as exc: st.error(f"Emergency scoring failed: {type(exc).__name__}: {exc}")
            alerts=st.session_state.get("emergency_results")
            if alerts is not None:
                show=[x for x in ["risk_score","review_required","section_name","division_name","complaint_date","complaint_time"] if x in alerts]
                st.dataframe(alerts[show].sort_values("risk_score",ascending=False),use_container_width=True,hide_index=True)
            else: st.caption("No emergency scoring run has been requested in this session.")
        with c2:
            st.subheader("Outage cluster candidates")
            st.caption("Candidates are heuristic detections; they are not confirmed outages.")
            n2=st.slider("Chronological records",1000,20000,5000,step=1000,key="out_n")
            level=st.selectbox("Administrative level",["section_name","sub_division_name","division_name"])
            if st.button("Detect outage candidates",type="primary"):
                try:
                    from src.outage_detection import OutageConfig,detect_outage_clusters
                    sample=d.tail(min(n2,len(d))).reset_index(drop=True)
                    found=detect_outage_clusters(sample,OutageConfig(geo_level=level))
                    st.session_state["outage_results"]=found
                except Exception as exc: st.error(f"Outage detection failed: {type(exc).__name__}: {exc}")
            found=st.session_state.get("outage_results")
            if found is not None:
                st.metric("Candidate clusters",len(found))
                if len(found): st.dataframe(found,use_container_width=True,hide_index=True)
                else: st.info("No candidate clusters detected in this sample.")
            else: st.caption("No outage detection run has been requested in this session.")
    st.subheader("Geographic distribution")
    st.info("No latitude/longitude fields are exposed by the current dataset. Administrative area charts are used instead of inferred map coordinates.")

elif page == "SLA & Resolution Tracking":
    header("SLA & resolution tracking","Interpret response deadlines with explicit rule ambiguity and missing-data states.","SERVICE PERFORMANCE")
    d,err=section_data("val")
    if d is None: st.warning(f"SLA data unavailable: {err}")
    else:
        a,b=st.columns(2)
        with a: count=st.slider("Records to evaluate",100,10000,2000,step=100)
        with b: now_mode=st.selectbox("Reference time",["Historical evaluation (latest record + 60 days)","Current time"])
        if st.button("Compute SLA status",type="primary"):
            try:
                table=sla_monitor.compute_sla_table(d.tail(min(count,len(d))).reset_index(drop=True),rules=get_rules())
                now=table.registered_at.max()+pd.Timedelta(days=60) if now_mode.startswith("Historical") else pd.Timestamp.now()
                table["sla_status"]=sla_monitor.classify_sla_status(table,now=now)
                st.session_state["sla_results"]=table
            except Exception as exc: st.error(f"SLA calculation failed: {type(exc).__name__}: {exc}")
        table=st.session_state.get("sla_results")
        if table is not None:
            status=table.sla_status.astype(str)
            mapping={"within_sla":"Within SLA","resolved_within_sla":"Within SLA","overdue":"Overdue","resolved_after_sla":"Confirmed Breach","ambiguous_rule":"Ambiguous Rule Mapping","possible_breach_zone":"Ambiguous Rule Mapping","missing_information":"Missing Information","manual_review_required":"Manual Review Required"}
            display=status.map(lambda x:mapping.get(x,x.replace("_"," ").title()))
            counts=display.value_counts()
            cols=st.columns(4)
            for col,label in zip(cols,["Within SLA","Confirmed Breach","Overdue","Ambiguous Rule Mapping"]):
                with col: metric(label,f"{int(counts.get(label,0)):,}","Computed SLA records")
            st.subheader("SLA status distribution")
            st.plotly_chart(px.bar(counts.rename_axis("Status").reset_index(name="Complaints"),x="Status",y="Complaints",color="Status",color_discrete_sequence=["#16845B","#D94B4B","#D99A24","#738196"]),use_container_width=True)
            filters=[c for c in ["complaint_type","section_name","sla_status"] if c in table]
            with st.expander("Filters"): 
                selected={c:st.multiselect(c.replace("_"," ").title(),sorted(table[c].dropna().astype(str).unique())) for c in filters}
            view=table.copy()
            for c,values in selected.items():
                if values: view=view[view[c].astype(str).isin(values)]
            st.dataframe(view,use_container_width=True,hide_index=True)
            st.download_button("Download SLA table",view.to_csv(index=False),"gridintel_sla.csv","text/csv")
            st.caption("SLA calculations depend on rule mapping. Multiple candidate rules are reported by the SLA engine; ambiguous cases are not represented as confirmed violations.")
        else: st.info("Run the SLA calculation to inspect status and rule coverage.")

elif page == "Analytics & Reports":
    header("Analytics & reports","Explore historical demand and export the underlying operational records.","ANALYTICS")
    d,err=section_data("val")
    if d is None: st.warning(f"Analytics data unavailable: {err}")
    else:
        c1,c2,c3=st.columns(3)
        with c1: area=st.selectbox("Administrative area",["All"]+sorted(d.section_name.dropna().astype(str).unique()) if "section_name" in d else ["All"])
        with c2: cat_col="complaint_type" if "complaint_type" in d else "category" if "category" in d else None; cat=st.selectbox("Category",["All"]+(sorted(d[cat_col].dropna().astype(str).unique()) if cat_col else []))
        with c3: source=st.selectbox("Source",["All"]+(sorted(d.source.dropna().astype(str).unique()) if "source" in d else []))
        view=d.copy()
        if area!="All" and "section_name" in view: view=view[view.section_name.astype(str)==area]
        if cat!="All" and cat_col: view=view[view[cat_col].astype(str)==cat]
        if source!="All" and "source" in view: view=view[view.source.astype(str)==source]
        if "complaint_date" in view:
            dates=pd.to_datetime(view.complaint_date,errors="coerce").dropna()
            if len(dates):
                dr=st.date_input("Date range",value=(dates.min().date(),dates.max().date()))
                if isinstance(dr,tuple) and len(dr)==2:
                    dt=pd.to_datetime(view.complaint_date,errors="coerce"); view=view[(dt>=pd.Timestamp(dr[0]))&(dt<=pd.Timestamp(dr[1])+pd.Timedelta(days=1))]
        left,right=st.columns(2)
        with left:
            st.subheader("Complaint trend")
            if "complaint_date" in view:
                trend=pd.to_datetime(view.complaint_date,errors="coerce").dropna().dt.to_period("M").astype(str).value_counts().sort_index()
                if len(trend): st.plotly_chart(px.area(x=trend.index,y=trend.values,labels={"x":"Month","y":"Complaints"},color_discrete_sequence=["#2878D0"]),use_container_width=True)
                else: chart_or_empty(None)
        with right:
            st.subheader("Category distribution")
            if cat_col: st.plotly_chart(px.bar(view[cat_col].fillna("Unknown").value_counts().head(10).rename_axis("Category").reset_index(name="Complaints"),x="Complaints",y="Category",orientation="h",color_discrete_sequence=["#142B49"]),use_container_width=True)
            else: chart_or_empty(None)
        left,right=st.columns(2)
        with left:
            st.subheader("Office workload")
            office="office_that_resolved_it" if "office_that_resolved_it" in view else None
            if office: st.plotly_chart(px.bar(view[office].fillna("Unknown").value_counts().rename_axis("Office").reset_index(name="Complaints"),x="Office",y="Complaints",color_discrete_sequence=["#2878D0"]),use_container_width=True)
            else: chart_or_empty(None,"Resolved office labels are unavailable.")
        with right:
            st.subheader("Resolution-time analysis")
            if "resolution_hours" in view: st.plotly_chart(px.histogram(view,x="resolution_hours",nbins=40,color_discrete_sequence=["#2878D0"]),use_container_width=True)
            else: st.info("Actual resolution duration is unavailable in this split.")
        st.caption("Emergency, SLA, duplicate and outage performance metrics are available in validated reports; operational alert counts require running the corresponding analysis against the selected records.")
        st.download_button("Download filtered records",view.to_csv(index=False),"gridintel_analytics.csv","text/csv")
