"""
UMD Counseling Center - No-Show Prediction Dashboard
Counseling center theme: warm light, UMD red + teal, calm and professional.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.patches as mpatches
import joblib, os, base64
from datetime import datetime, date

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UMD Counseling - No-Show Prediction",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design tokens ──────────────────────────────────────────────────────────────
RED    = "#E03A3E"
GOLD   = "#FFD200"
TEAL   = "#0D9488"
AMBER  = "#F59E0B"
BLUE   = "#3B82F6"
INDIGO = "#6366F1"
SLATE  = "#64748B"
BORDER = "#E8E4DF"
BG     = "#F8F7F4"
WHITE  = "#FFFFFF"
TEXT   = "#1C1917"
MUTED  = "#9C9289"
CARD   = "#FFFFFF"
GREEN  = "#0D9488"

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
[data-testid="stAppViewContainer"] {
    background-color: #F8F7F4 !important;
}
[data-testid="stHeader"] { background: transparent !important; box-shadow: none !important; }
.block-container { padding: 0 2.2rem 2rem !important; max-width: 1440px; }
#MainMenu, footer { visibility: hidden; }

/* ── Top banner ── */
.top-banner {
    background: linear-gradient(100deg, #1C1917 0%, #2C2420 50%, #3B1F1F 100%);
    border-radius: 0 0 20px 20px;
    padding: 22px 32px 20px;
    margin: 0 0 22px 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.top-banner-title {
    font-size: 1.25rem; font-weight: 800; color: #FFFFFF;
    letter-spacing: -0.3px; line-height: 1.2;
}
.top-banner-sub {
    font-size: 0.78rem; color: #A8A29E; margin-top: 3px; font-weight: 400;
}
.top-banner-right {
    display: flex; gap: 24px; align-items: center;
}
.top-stat {
    text-align: center;
}
.top-stat-val {
    font-size: 1.4rem; font-weight: 800; color: #FFD200; line-height: 1;
}
.top-stat-lbl {
    font-size: 0.65rem; color: #A8A29E; text-transform: uppercase;
    letter-spacing: 0.8px; margin-top: 3px;
}
.top-divider {
    width: 1px; height: 36px; background: rgba(255,255,255,0.12);
}
.live-dot {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(13,148,136,0.2); border: 1px solid rgba(13,148,136,0.4);
    border-radius: 999px; padding: 4px 12px;
    font-size: 0.7rem; font-weight: 600; color: #5EEAD4;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #FEFDFB !important;
    border-right: 1px solid #E8E4DF !important;
    box-shadow: 2px 0 16px rgba(0,0,0,0.04) !important;
}
[data-testid="stSidebar"] * { color: #1C1917 !important; }
[data-testid="stSidebar"] hr { border-color: #F0EDE8 !important; margin: 14px 0; }
[data-testid="stSidebar"] .stSelectbox label {
    font-size: 0.72rem !important; font-weight: 700 !important;
    color: #9C9289 !important; text-transform: uppercase; letter-spacing: 0.8px;
}

.sb-logo-wrap {
    padding: 20px 4px 8px;
    border-bottom: 1px solid #F0EDE8;
    margin-bottom: 4px;
}
.sb-name {
    font-size: 0.82rem; font-weight: 700; color: #1C1917;
    margin-top: 10px; letter-spacing: -0.2px;
}
.sb-tagline {
    font-size: 0.68rem; color: #9C9289; margin-top: 2px;
}
.sb-pill {
    display: inline-flex; align-items: center; gap: 5px;
    background: #F0FDF9; border: 1px solid #99F6E4;
    color: #0F766E; border-radius: 999px; padding: 3px 10px;
    font-size: 0.68rem; font-weight: 600; margin-top: 8px;
}

.sb-section-lbl {
    font-size: 0.68rem; font-weight: 700; color: #9C9289;
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px;
}
.sb-stat-row { display: flex; gap: 8px; margin-top: 4px; }
.sb-stat {
    flex: 1; background: #F8F7F4; border: 1px solid #E8E4DF;
    border-radius: 10px; padding: 10px 8px; text-align: center;
}
.sb-stat-val { font-size: 1.1rem; font-weight: 800; color: #1C1917; }
.sb-stat-lbl {
    font-size: 0.6rem; color: #9C9289; text-transform: uppercase;
    letter-spacing: 0.5px; margin-top: 2px;
}
.sb-info {
    font-size: 0.68rem; color: #C4BDB5; line-height: 1.9;
}

/* ── KPI Cards ── */
.kpi {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 18px 16px 14px;
    border: 1px solid #E8E4DF;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 4px 12px rgba(0,0,0,0.03);
    position: relative; overflow: hidden;
    transition: transform 0.15s;
}
.kpi:hover { transform: translateY(-1px); }
.kpi-accent { position: absolute; top: 0; left: 0; right: 0; height: 3px; border-radius: 16px 16px 0 0; }
.kpi-icon { font-size: 1.3rem; margin-bottom: 8px; }
.kpi-val {
    font-size: 1.9rem; font-weight: 800; color: #1C1917;
    line-height: 1; margin: 2px 0; letter-spacing: -1px;
}
.kpi-lbl {
    font-size: 0.66rem; font-weight: 700; color: #9C9289;
    text-transform: uppercase; letter-spacing: 0.8px; margin-top: 4px;
}
.kpi-delta { font-size: 0.72rem; font-weight: 500; margin-top: 4px; }

/* ── Section headers ── */
.sh {
    font-size: 0.75rem; font-weight: 700; color: #64748B;
    text-transform: uppercase; letter-spacing: 1.2px;
    border-left: 3px solid #0D9488; padding-left: 10px;
    margin: 24px 0 14px;
}
.sh-red { border-left-color: #E03A3E; }

/* ── Profile card ── */
.prof-card {
    background: linear-gradient(120deg, #FFFDF9 0%, #FFFFFF 55%, #F0FDF9 100%);
    border: 1px solid #E8E4DF;
    border-radius: 20px;
    padding: 22px 26px;
    margin-bottom: 4px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.prof-name {
    font-size: 1.5rem; font-weight: 800; color: #1C1917; letter-spacing: -0.5px;
}
.prof-id { font-size: 0.78rem; color: #9C9289; font-weight: 500; margin-bottom: 12px; }

.chip {
    display: inline-flex; align-items: center; gap: 5px;
    background: #F8F7F4; border: 1px solid #E8E4DF; border-radius: 999px;
    padding: 5px 12px; font-size: 0.76rem; font-weight: 500; color: #57534E;
    margin: 3px 3px;
}

/* ── Risk badge ── */
.rb {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 18px; border-radius: 999px; font-weight: 700; font-size: 0.86rem;
}
.rb-high { background: #FEF2F2; color: #DC2626; border: 1.5px solid #FCA5A5; }
.rb-med  { background: #FFFBEB; color: #D97706; border: 1.5px solid #FCD34D; }
.rb-low  { background: #F0FDF9; color: #0F766E; border: 1.5px solid #99F6E4; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px; background: #F0EDE8; border-radius: 14px; padding: 4px;
    border: 1px solid #E8E4DF;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px; padding: 9px 22px; font-weight: 600; font-size: 0.84rem;
    color: #78716C !important; background: transparent !important; border: none !important;
}
.stTabs [aria-selected="true"] {
    background: #FFFFFF !important; color: #E03A3E !important;
    box-shadow: 0 1px 6px rgba(0,0,0,0.08) !important;
    border: 1px solid #E8E4DF !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 20px; }

/* ── Cards ── */
.card {
    background: #FFFFFF; border: 1px solid #E8E4DF; border-radius: 16px;
    padding: 22px; box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}

/* ── Info banner ── */
.info-banner {
    background: linear-gradient(90deg, #F0FDF9, #FEFCE8);
    border: 1px solid #99F6E4; border-radius: 12px;
    padding: 12px 18px; margin-bottom: 16px;
    font-size: 0.8rem; color: #134E4A;
    display: flex; align-items: center; gap: 10px;
}

/* ── Predict placeholder ── */
.pred-placeholder {
    background: linear-gradient(135deg, #FFFDF9, #F0FDF9);
    border: 2px dashed #C4B5A5; border-radius: 20px;
    padding: 60px 24px; text-align: center;
}

/* ── Action boxes ── */
.action-high {
    background: linear-gradient(90deg, #FEF2F2, #FFF7F7);
    border: 1px solid #FECACA; border-radius: 14px; padding: 16px 20px;
}
.action-med {
    background: linear-gradient(90deg, #FFFBEB, #FFFEF5);
    border: 1px solid #FDE68A; border-radius: 14px; padding: 16px 20px;
}
.action-low {
    background: linear-gradient(90deg, #F0FDF9, #F7FFFE);
    border: 1px solid #99F6E4; border-radius: 14px; padding: 16px 20px;
}

/* ── Factor chips ── */
.fc {
    display: inline-block; background: #FEF2F2; border: 1px solid #FECACA;
    border-radius: 8px; padding: 4px 11px; font-size: 0.76rem; color: #B91C1C;
    margin: 3px 3px; font-weight: 500;
}
.fc-ok {
    background: #F0FDF9; border-color: #99F6E4; color: #0F766E;
}

/* ── Form ── */
.stForm { background: #FFFFFF; border: 1px solid #E8E4DF; border-radius: 16px; padding: 6px; }
.stButton>button {
    background: linear-gradient(135deg, #E03A3E, #C42D31) !important;
    color: #fff !important; border: none !important; border-radius: 12px !important;
    font-weight: 700 !important; font-size: 0.9rem !important;
    box-shadow: 0 4px 14px rgba(224,58,62,0.28) !important;
    transition: all 0.15s !important; padding: 12px !important;
}
.stButton>button:hover {
    box-shadow: 0 6px 22px rgba(224,58,62,0.40) !important;
    transform: translateY(-1px) !important;
}

/* ── Metric ── */
[data-testid="metric-container"] {
    background: #FFFFFF; border: 1px solid #E8E4DF; border-radius: 14px;
    padding: 14px 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border-radius: 14px; overflow: hidden; border: 1px solid #E8E4DF !important;
}

/* ── Alerts ── */
.stAlert { border-radius: 12px !important; }

/* ── Divider ── */
.soft-divider {
    border: none; border-top: 1px solid #F0EDE8; margin: 16px 0;
}

/* ── Footer note ── */
.footer-note {
    text-align: center; font-size: 0.68rem; color: #C4BDB5;
    margin-top: 32px; padding-top: 16px; border-top: 1px solid #F0EDE8;
}
</style>
""", unsafe_allow_html=True)

# ── Matplotlib theme ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":   "#FFFFFF",
    "axes.facecolor":     "#FFFFFF",
    "axes.edgecolor":     "#E8E4DF",
    "axes.labelcolor":    "#78716C",
    "axes.titlecolor":    "#1C1917",
    "xtick.color":        "#A8A29E",
    "ytick.color":        "#A8A29E",
    "grid.color":         "#F5F3F0",
    "grid.linewidth":     0.8,
    "text.color":         "#1C1917",
    "figure.dpi":         130,
    "font.family":        "sans-serif",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.spines.left":   False,
    "axes.spines.bottom": False,
})

# ── Constants ──────────────────────────────────────────────────────────────────
YEAR_MAP  = {"Freshman":1,"Sophomore":2,"Junior":3,"Senior":4,"Graduate":5}
GPA_MAP   = {"<2.0":1,"2.0-2.5":2,"2.5-3.0":3,"3.0-3.5":4,"3.5-4.0":5}
MH_MAP    = {"Mild":1,"Moderate":2,"Severe":3}
DIST_MAP  = {"On-Campus":1,"Near (<1 mile)":2,"Far (>1 mile)":3}
WX_MAP    = {"Clear":0,"Cloudy":1,"Rain":2,"Snow":3}
FALL_START   = datetime(2025,8,25)
SPRING_START = datetime(2026,1,26)
APPT_TYPES   = ["Follow-up","Initial Intake","Group Session","Crisis"]
TIME_SLOTS   = ["8:00 AM","9:00 AM","10:00 AM","11:00 AM","12:00 PM",
                "1:00 PM","2:00 PM","3:00 PM","4:00 PM","5:00 PM"]

# ── Load ───────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("data/synthetic/umd_counseling_appointments.csv",
                       parse_dates=["scheduled_date","appointment_date"])

@st.cache_resource
def load_model():
    model     = joblib.load("models/best_model_v2.pkl")
    feats     = joblib.load("models/feature_list.pkl")
    threshold = joblib.load("models/best_threshold.pkl")
    return model, feats, threshold

df_all                  = load_data()
model, FEATS, THRESHOLD = load_model()

# ── Helpers ────────────────────────────────────────────────────────────────────
def sem_info(d: date):
    dt = datetime(d.year, d.month, d.day)
    if FALL_START <= dt <= datetime(2025,12,12):
        return "Fall 2025", min((dt-FALL_START).days//7+1, 16), 0
    if SPRING_START <= dt <= datetime(2026,5,15):
        return "Spring 2026", min((dt-SPRING_START).days//7+1, 16), 1
    return None, None, None

def parse_hour(s):
    h = int(s.split(":")[0])
    if "PM" in s and h != 12: h += 12
    return h

def predict(fd):
    row  = pd.DataFrame([{f: fd.get(f,0) for f in FEATS}])
    prob = model.predict_proba(row)[0,1]
    tier = "High" if prob >= THRESHOLD else "Medium" if prob >= .20 else "Low"
    return round(prob, 4), tier

def score_df(sdf):
    rows = []
    for _, r in sdf.iterrows():
        at = r.get("appointment_type","Follow-up"); h = parse_hour(r["appointment_time"])
        dm = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4}
        fd = {f:0 for f in FEATS}
        fd.update({
            "semester_week":r["semester_week"],"is_exam_week":r["is_exam_week"],
            "days_until_appointment":r["days_until_appointment"],"reminder_sent":r["reminder_sent"],
            "prior_appointments":r["prior_appointments"],"prior_no_shows":r["prior_no_shows"],
            "historical_noshow_rate":r["historical_noshow_rate"],
            "appointment_hour":h,"is_edge_timeslot":int(r["appointment_time"] in ["8:00 AM","5:00 PM"]),
            "day_num":dm.get(r["day_of_week"],2),"is_monday_friday":int(r["day_of_week"] in ["Monday","Friday"]),
            "year_encoded":YEAR_MAP.get(r["year_of_study"],3),"gpa_encoded":GPA_MAP.get(r["gpa_range"],3),
            "mh_encoded":MH_MAP.get(r["mental_health_severity"],2),"dist_encoded":DIST_MAP.get(r["distance_category"],1),
            "weather_encoded":WX_MAP.get(r["weather"],0),"is_bad_weather":int(r["weather"] in ["Rain","Snow"]),
            "semester_encoded":int(r["semester"]=="Spring 2026"),
            f"appointment_type_{at.replace(' ','_').replace('-','-' if at=='Follow-up' else '_')}":1,
            f"insurance_type_{r['insurance_type'].replace(' ','_')}":1,
        })
        p, t = predict(fd); rows.append({"prob":p,"tier":t})
    return pd.concat([sdf.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

def badge(tier):
    cls = {"High":"rb-high","Medium":"rb-med","Low":"rb-low"}[tier]
    dot = {"High":"🔴","Medium":"🟡","Low":"🟢"}[tier]
    return f'<span class="rb {cls}">{dot} {tier} Risk</span>'

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    logo_path = "ucc-logo_0.avif"
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as f:
            logo_b64 = base64.b64encode(f.read()).decode()
        st.markdown(
            f'<div class="sb-logo-wrap">'
            f'<img src="data:image/avif;base64,{logo_b64}" width="160" style="display:block">'
            f'<div class="sb-name">No-Show Prediction</div>'
            f'<div class="sb-tagline">Appointment Risk Intelligence</div>'
            f'<div><span class="sb-pill">● Live System</span></div>'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="sb-logo-wrap">'
            '<div style="font-size:2.2rem">🏛️</div>'
            '<div class="sb-name">No-Show Prediction</div>'
            '<div class="sb-tagline">Appointment Risk Intelligence</div>'
            '<div><span class="sb-pill">● Live System</span></div>'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown('<p class="sb-section-lbl">Student Lookup</p>', unsafe_allow_html=True)
    selected_id = st.selectbox("Student ID", sorted(df_all["student_id"].unique()), label_visibility="collapsed")

    st.markdown("---")
    st.markdown('<p class="sb-section-lbl">Center Overview</p>', unsafe_allow_html=True)
    cn  = df_all["no_show"].mean()
    nhi = (df_all.groupby("student_id")["no_show"].mean() > 0.30).sum()
    tot = df_all["student_id"].nunique()
    st.markdown(f"""
    <div class="sb-stat-row">
      <div class="sb-stat">
        <div class="sb-stat-val">{cn:.1%}</div>
        <div class="sb-stat-lbl">No-Show Rate</div>
      </div>
      <div class="sb-stat">
        <div class="sb-stat-val" style="color:#E03A3E">{nhi}</div>
        <div class="sb-stat-lbl">High-Risk</div>
      </div>
    </div>
    <div class="sb-stat-row" style="margin-top:8px">
      <div class="sb-stat">
        <div class="sb-stat-val">{tot}</div>
        <div class="sb-stat-lbl">Students</div>
      </div>
      <div class="sb-stat">
        <div class="sb-stat-val">{len(df_all):,}</div>
        <div class="sb-stat-lbl">Appointments</div>
      </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="sb-info">
      🤖 &nbsp;Model: Logistic Regression<br>
      📊 &nbsp;Threshold: 0.41 (F1-optimized)<br>
      📁 &nbsp;Synthetic pilot dataset<br>
      📅 &nbsp;Fall 2025 - Spring 2026<br>
      🏛️ &nbsp;UMD Counseling Center
    </div>""", unsafe_allow_html=True)

# ── Student data ───────────────────────────────────────────────────────────────
sdf = df_all[df_all["student_id"] == selected_id].sort_values("appointment_date")
if sdf.empty: st.error("No records found."); st.stop()

p         = sdf.iloc[0]
year_s    = p["year_of_study"]; gpa  = p["gpa_range"]
mh        = p["mental_health_severity"]; dist = p["distance_category"]
ins       = p["insurance_type"]
n_appts   = len(sdf); n_ns = int(sdf["no_show"].sum())
ns_rate   = sdf["no_show"].mean(); ctr_avg = df_all["no_show"].mean()
hist_rate = round(n_ns/n_appts if n_appts > 0 else 0.0, 3)
last_dt   = sdf["appointment_date"].max().date()
ov_tier   = "High" if ns_rate > 0.35 else "Medium" if ns_rate > 0.15 else "Low"
diff      = ns_rate - ctr_avg

# ── Top banner ─────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="top-banner">
  <div>
    <div class="top-banner-title">UMD Counseling Center</div>
    <div class="top-banner-sub">No-Show Prediction Dashboard &nbsp;·&nbsp; DATA759 Research Project &nbsp;·&nbsp; Pilot Cohort 2025-26</div>
  </div>
  <div class="top-banner-right">
    <div class="top-stat">
      <div class="top-stat-val">{len(df_all):,}</div>
      <div class="top-stat-lbl">Appointments</div>
    </div>
    <div class="top-divider"></div>
    <div class="top-stat">
      <div class="top-stat-val">{df_all["student_id"].nunique()}</div>
      <div class="top-stat-lbl">Students</div>
    </div>
    <div class="top-divider"></div>
    <div class="top-stat">
      <div class="top-stat-val">{ctr_avg:.1%}</div>
      <div class="top-stat-lbl">No-Show Rate</div>
    </div>
    <div class="top-divider"></div>
    <div><span class="live-dot">● Live</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Profile header ─────────────────────────────────────────────────────────────
border_c = {'High':'#FECACA','Medium':'#FDE68A','Low':'#99F6E4'}[ov_tier]
st.markdown(f"""
<div class="prof-card" style="border-color:{border_c}">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px">
    <div>
      <div class="prof-name">Student {selected_id}</div>
      <div class="prof-id">UMD Counseling Center &nbsp;·&nbsp; Pilot Cohort 2025-26 &nbsp;·&nbsp; Last seen: {last_dt}</div>
      <div style="margin-top:6px">
        <span class="chip">🎓 {year_s}</span>
        <span class="chip">📊 GPA {gpa}</span>
        <span class="chip">🧠 {mh} Severity</span>
        <span class="chip">📍 {dist}</span>
        <span class="chip">🏥 {ins}</span>
      </div>
    </div>
    <div style="text-align:right;flex-shrink:0">
      {badge(ov_tier)}
      <div style="font-size:0.72rem;color:#9C9289;margin-top:8px">
        {'↑ ' if diff>0 else '↓ '}{abs(diff):.0%} vs center average
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

# ── KPI row ────────────────────────────────────────────────────────────────────
k1,k2,k3,k4,k5 = st.columns(5)

def kpi_card(col, icon, val, label, color, delta=None):
    delta_html = f'<div class="kpi-delta" style="color:{color}">{delta}</div>' if delta else ""
    col.markdown(f"""
    <div class="kpi">
      <div class="kpi-accent" style="background:{color}"></div>
      <div class="kpi-icon">{icon}</div>
      <div class="kpi-val">{val}</div>
      <div class="kpi-lbl">{label}</div>
      {delta_html}
    </div>""", unsafe_allow_html=True)

kpi_card(k1, "🗓️", n_appts,          "Total Appointments", BLUE)
kpi_card(k2, "⚠️", n_ns,             "Missed Sessions",    RED)
kpi_card(k3, "📉", f"{ns_rate:.0%}", "No-Show Rate",
         RED if ns_rate>0.3 else AMBER if ns_rate>0.15 else TEAL,
         f"{'↑' if diff>0 else '↓'} {abs(diff):.0%} vs avg")
kpi_card(k4, "✅", f"{1-ns_rate:.0%}","Attendance Rate",
         TEAL if ns_rate<0.2 else AMBER)
kpi_card(k5, "📚", sdf["semester"].nunique(), "Semesters", INDIGO)

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📋  Appointment History", "📊  Analytics", "🔮  Predict Risk"])

# ══════════════════════════════════════════════════════════════════════
# TAB 1 - History
# ══════════════════════════════════════════════════════════════════════
with tab1:
    scored = score_df(sdf)
    st.markdown('<div class="sh sh-red">Timeline — Attendance vs Predicted Risk</div>', unsafe_allow_html=True)

    fig, ax1 = plt.subplots(figsize=(14,4))
    fig.patch.set_facecolor(WHITE); ax1.set_facecolor(WHITE)

    bar_c = [TEAL if v==0 else RED for v in scored["no_show"]]
    ax1.bar(range(len(scored)), scored["no_show"],
            color=bar_c, alpha=0.22, width=0.75, zorder=2)

    ax2 = ax1.twinx(); ax2.set_facecolor(WHITE)
    ax2.plot(range(len(scored)), scored["prob"],
             color=RED, lw=2, marker="o", markersize=3.5, zorder=5)
    ax2.fill_between(range(len(scored)), scored["prob"], alpha=0.06, color=RED)
    ax2.axhline(0.40, color=RED,   linestyle="--", lw=1, alpha=0.35, label="High (0.40)")
    ax2.axhline(0.20, color=AMBER, linestyle=":",  lw=1, alpha=0.40, label="Medium (0.20)")
    ax2.set_ylim(0,1); ax2.set_ylabel("Risk Score", color=RED, fontsize=9)
    ax2.tick_params(axis="y", labelcolor=RED)

    ax1.set_yticks([0,1]); ax1.set_yticklabels(["Attended","No-Show"], fontsize=8)
    ax1.set_xlabel("Appointment # (chronological)", fontsize=9)
    ax1.set_ylabel("Actual Outcome", fontsize=9, color=SLATE)
    ax1.set_title(f"Appointment History - {selected_id}",
                  fontweight="bold", fontsize=11, color=TEXT, pad=12)
    ax1.yaxis.grid(True, linewidth=0.6, color="#F5F3F0")

    handles = [
        mpatches.Patch(color=TEAL, alpha=0.4, label="Attended"),
        mpatches.Patch(color=RED,  alpha=0.4, label="No-Show"),
        plt.Line2D([0],[0], color=RED, lw=2, label="Predicted risk"),
    ]
    ax1.legend(handles=handles, loc="upper left", fontsize=8, facecolor=WHITE, edgecolor=BORDER)
    ax2.legend(loc="upper right", fontsize=8, facecolor=WHITE, edgecolor=BORDER)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown('<div class="sh">All Appointments</div>', unsafe_allow_html=True)

    disp = scored[[
        "appointment_date","appointment_time","day_of_week","semester",
        "semester_week","is_exam_week","appointment_type","counselor_id",
        "reminder_sent","weather","prior_no_shows","prob","tier","no_show"
    ]].copy()
    disp["appointment_date"] = disp["appointment_date"].dt.date
    disp["prob"]          = (disp["prob"]*100).round(1).astype(str)+"%"
    disp["no_show"]       = disp["no_show"].map({0:"✅ Attended",1:"❌ No-Show"})
    disp["reminder_sent"] = disp["reminder_sent"].map({0:"No",1:"Yes"})
    disp["is_exam_week"]  = disp["is_exam_week"].map({0:"-",1:"⚠️ Yes"})
    disp.columns = ["Date","Time","Day","Semester","Wk","Exam?","Type","Counselor",
                    "Reminder","Weather","Prior NS","Risk %","Tier","Outcome"]

    def hl(row):
        c = {"High":"rgba(239,68,68,0.05)","Medium":"rgba(245,158,11,0.05)",
             "Low":"rgba(13,148,136,0.05)"}.get(row["Tier"],"")
        return [f"background-color:{c}"]*len(row)

    st.dataframe(disp.style.apply(hl, axis=1), use_container_width=True, height=340)

# ══════════════════════════════════════════════════════════════════════
# TAB 2 - Analytics
# ══════════════════════════════════════════════════════════════════════
with tab2:
    if n_appts < 3:
        st.info("Need at least 3 appointments to show analytics.")
    else:
        st.markdown('<div class="sh sh-red">Breakdown for This Student</div>', unsafe_allow_html=True)

        fig, axes = plt.subplots(2,3, figsize=(16,8))
        fig.patch.set_facecolor(BG)
        for ax in axes.flat:
            ax.set_facecolor(WHITE)
            for sp in ax.spines.values(): sp.set_visible(False)
            ax.tick_params(colors=SLATE)

        def bar_plot(ax, data, title, rot=0):
            clrs = [RED if v>0.3 else AMBER if v>0.15 else TEAL for v in data.values]
            ax.bar(range(len(data)), data.values*100, color=clrs,
                   edgecolor=WHITE, width=0.65, zorder=3)
            ax.yaxis.grid(True, color="#F5F3F0", zorder=0)
            for i,v in enumerate(data.values):
                ax.text(i, v*100+0.5, f"{v:.0%}", ha="center",
                        fontsize=8.5, fontweight="600", color=TEXT)
            ax.set_xticks(range(len(data)))
            ax.set_xticklabels(data.index, rotation=rot, ha="right" if rot else "center", fontsize=8)
            ax.yaxis.set_major_formatter(mtick.PercentFormatter())
            ax.axhline(ns_rate*100, color=MUTED, linestyle="--", lw=1, alpha=0.5)
            ax.set_title(title, fontweight="700", fontsize=10, color=TEXT, pad=10)

        bt = sdf.groupby("appointment_type")["no_show"].mean()
        if not bt.empty: bar_plot(axes[0,0], bt, "By Appointment Type", rot=18)

        do = ["Monday","Tuesday","Wednesday","Thursday","Friday"]
        bd = sdf.groupby("day_of_week")["no_show"].mean().reindex(do).dropna()
        if not bd.empty:
            clrs = [RED if d in ["Monday","Friday"] else BLUE for d in bd.index]
            axes[0,1].bar(range(len(bd)), bd.values*100, color=clrs, edgecolor=WHITE, width=0.65, zorder=3)
            axes[0,1].yaxis.grid(True, color="#F5F3F0", zorder=0)
            for i,v in enumerate(bd.values):
                axes[0,1].text(i, v*100+0.5, f"{v:.0%}", ha="center", fontsize=8.5, fontweight="600", color=TEXT)
            axes[0,1].set_xticks(range(len(bd)))
            axes[0,1].set_xticklabels([d[:3] for d in bd.index], fontsize=8)
            axes[0,1].yaxis.set_major_formatter(mtick.PercentFormatter())
            axes[0,1].axhline(ns_rate*100, color=MUTED, linestyle="--", lw=1, alpha=0.5)
            axes[0,1].set_title("By Day of Week", fontweight="700", fontsize=10, color=TEXT, pad=10)

        be = sdf.groupby("is_exam_week")["no_show"].mean()
        if not be.empty:
            lbl = {0:"Regular Week",1:"Exam Week"}
            clrs = [TEAL if k==0 else RED for k in be.index]
            axes[0,2].bar([lbl.get(k,k) for k in be.index], be.values*100,
                          color=clrs, edgecolor=WHITE, width=0.45, zorder=3)
            axes[0,2].yaxis.grid(True, color="#F5F3F0", zorder=0)
            for i,v in enumerate(be.values):
                axes[0,2].text(i, v*100+0.5, f"{v:.0%}", ha="center", fontsize=10, fontweight="700", color=TEXT)
            axes[0,2].yaxis.set_major_formatter(mtick.PercentFormatter())
            axes[0,2].set_title("Exam vs Regular Week", fontweight="700", fontsize=10, color=TEXT, pad=10)

        bts = sdf.groupby("appointment_time")["no_show"].mean()
        if not bts.empty:
            clrs2 = [RED if s in ["8:00 AM","5:00 PM"] else BLUE for s in bts.index]
            axes[1,0].bar(range(len(bts)), bts.values*100, color=clrs2, edgecolor=WHITE, width=0.7, zorder=3)
            axes[1,0].yaxis.grid(True, color="#F5F3F0", zorder=0)
            axes[1,0].set_xticks(range(len(bts)))
            axes[1,0].set_xticklabels(bts.index, rotation=45, ha="right", fontsize=7)
            axes[1,0].yaxis.set_major_formatter(mtick.PercentFormatter())
            axes[1,0].set_title("By Time Slot", fontweight="700", fontsize=10, color=TEXT, pad=10)

        br = sdf.groupby("reminder_sent")["no_show"].mean()
        if not br.empty:
            lbl_r = {0:"No Reminder",1:"Reminder Sent"}
            clrs_r = [RED if k==0 else TEAL for k in br.index]
            axes[1,1].bar([lbl_r.get(k,k) for k in br.index], br.values*100,
                          color=clrs_r, edgecolor=WHITE, width=0.4, zorder=3)
            axes[1,1].yaxis.grid(True, color="#F5F3F0", zorder=0)
            for i,v in enumerate(br.values):
                axes[1,1].text(i, v*100+0.5, f"{v:.0%}", ha="center", fontsize=10, fontweight="700", color=TEXT)
            axes[1,1].yaxis.set_major_formatter(mtick.PercentFormatter())
            axes[1,1].set_title("Reminder Impact", fontweight="700", fontsize=10, color=TEXT, pad=10)

        sc2 = score_df(sdf)
        axes[1,2].hist(sc2["prob"], bins=10, color=RED, edgecolor=WHITE, alpha=0.65, zorder=3)
        axes[1,2].yaxis.grid(True, color="#F5F3F0", zorder=0)
        axes[1,2].axvline(0.20, color=AMBER, linestyle="--", lw=1.5, label="Medium")
        axes[1,2].axvline(0.40, color=RED,   linestyle="--", lw=1.5, label="High")
        axes[1,2].set_xlabel("Risk Score", fontsize=9, color=SLATE)
        axes[1,2].set_ylabel("Count",      fontsize=9, color=SLATE)
        axes[1,2].set_title("Risk Score Distribution", fontweight="700", fontsize=10, color=TEXT, pad=10)
        axes[1,2].legend(fontsize=8, facecolor=WHITE, edgecolor=BORDER)

        plt.suptitle(f"Student Analytics - {selected_id}", fontsize=12,
                     fontweight="800", color=TEXT, y=1.01)
        fig.patch.set_facecolor(BG)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown('<div class="sh">vs. Center Average</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("This Student", f"{ns_rate:.1%}",
              delta=f"{diff:+.1%} vs avg", delta_color="inverse")
    m2.metric("Center Average", f"{ctr_avg:.1%}")
    m3.metric("Status",
              "⚠️ Above average" if diff > 0.05 else
              "✅ Below average" if diff < -0.05 else "Near average")

# ══════════════════════════════════════════════════════════════════════
# TAB 3 - Predict
# ══════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="sh sh-red">New Appointment Risk Prediction</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-banner">
      💡 Student profile is auto-filled from their history. Fill in the appointment details and click Predict.
    </div>""", unsafe_allow_html=True)

    left, right = st.columns([1,1], gap="large")

    with left:
        with st.form("pf"):
            st.markdown('<p style="font-size:0.78rem;font-weight:700;color:#78716C;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:12px">Appointment Details</p>', unsafe_allow_html=True)
            c1,c2 = st.columns(2)
            appt_date = c1.date_input("Date", value=date(2026,4,15),
                                      min_value=date(2025,8,25), max_value=date(2026,5,15))
            appt_time = c2.selectbox("Time", TIME_SLOTS, index=2)
            c3,c4 = st.columns(2)
            appt_type = c3.selectbox("Appointment Type", APPT_TYPES)
            weather   = c4.selectbox("Weather", ["Clear","Cloudy","Rain","Snow"])
            lead_days = st.slider("Booking Lead Time (days before)", 1, 30, 7)
            reminder  = st.checkbox("Reminder will be sent", value=True)

            st.markdown("---")
            st.markdown('<p style="font-size:0.76rem;font-weight:700;color:#78716C;margin-bottom:8px">Student Profile <span style="font-weight:400;color:#9C9289">(auto-filled)</span></p>', unsafe_allow_html=True)
            i1,i2,i3 = st.columns(3)
            i1.metric("Year", year_s)
            i2.metric("GPA", gpa)
            i3.metric("Prior No-Shows", f"{n_ns}/{n_appts}")

            go = st.form_submit_button("🔮  Predict No-Show Risk", use_container_width=True)

    with right:
        if go:
            sl, sw, se = sem_info(appt_date)
            if sl is None:
                st.error("Date is outside the semester range.")
            else:
                dn   = appt_date.strftime("%A")
                dnum = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4}.get(dn,2)
                hour = parse_hour(appt_time)
                is_ex  = int(sw in [7,8,15,16])
                is_edg = int(appt_time in ["8:00 AM","5:00 PM"])
                is_mf  = int(dn in ["Monday","Friday"])
                is_bwx = int(weather in ["Rain","Snow"])

                tk = ("appointment_type_Follow-up"      if appt_type=="Follow-up"     else
                      "appointment_type_Initial_Intake"  if appt_type=="Initial Intake" else
                      "appointment_type_Group_Session"   if appt_type=="Group Session"  else
                      "appointment_type_Crisis")
                ik = f"insurance_type_{ins.replace(' ','_')}"

                fd = {f:0 for f in FEATS}
                fd.update({
                    "semester_week":sw,"is_exam_week":is_ex,
                    "days_until_appointment":lead_days,"reminder_sent":int(reminder),
                    "prior_appointments":n_appts,"prior_no_shows":n_ns,
                    "historical_noshow_rate":hist_rate,
                    "appointment_hour":hour,"is_edge_timeslot":is_edg,
                    "day_num":dnum,"is_monday_friday":is_mf,
                    "year_encoded":YEAR_MAP.get(year_s,3),"gpa_encoded":GPA_MAP.get(gpa,3),
                    "mh_encoded":MH_MAP.get(mh,2),"dist_encoded":DIST_MAP.get(dist,1),
                    "weather_encoded":WX_MAP.get(weather,0),"is_bad_weather":is_bwx,
                    "semester_encoded":se, tk:1, ik:1,
                })
                prob, tier = predict(fd)
                pct = round(prob*100, 1)
                tc  = RED if tier=="High" else AMBER if tier=="Medium" else TEAL

                # Gauge chart
                fig, ax = plt.subplots(figsize=(6,2.8))
                fig.patch.set_facecolor(WHITE); ax.set_facecolor(WHITE)
                for sp in ax.spines.values(): sp.set_visible(False)
                ax.barh([""], [20],        color="#F0FDF9", height=0.5)
                ax.barh([""], [20], left=20, color="#FFFBEB", height=0.5)
                ax.barh([""], [60], left=40, color="#FEF2F2", height=0.5)
                ax.barh([""], [pct], color=tc, height=0.35, alpha=0.9, zorder=5)
                ax.text(10,0,"LOW",  ha="center",va="center",fontsize=7.5,color=TEAL, fontweight="700")
                ax.text(30,0,"MED",  ha="center",va="center",fontsize=7.5,color=AMBER,fontweight="700")
                ax.text(70,0,"HIGH", ha="center",va="center",fontsize=7.5,color=RED,  fontweight="700")
                ax.axvline(20, color=BORDER, lw=2); ax.axvline(40, color=BORDER, lw=2)
                ax.text(pct, 0.32, f"{pct}%", ha="center", va="bottom",
                        fontsize=16, fontweight="800", color=tc)
                ax.set_xlim(0,100); ax.set_ylim(-0.45,0.6)
                ax.set_xticks([0,20,40,60,80,100])
                ax.tick_params(axis="x", labelsize=8, colors=MUTED)
                ax.set_yticks([])
                ax.set_title("Predicted No-Show Probability", fontsize=10,
                             fontweight="700", color=TEXT, pad=10)
                plt.tight_layout()
                st.pyplot(fig); plt.close()

                st.markdown(f"""
                <div style="text-align:center;margin:12px 0 16px">
                  {badge(tier)}
                  <div style="font-size:0.78rem;color:#9C9289;margin-top:8px">
                    {sl} &nbsp;·&nbsp; Week {sw}{' &nbsp;·&nbsp; ⚠️ Exam Week' if is_ex else ''}<br>
                    {dn} @ {appt_time}
                  </div>
                </div>""", unsafe_allow_html=True)

                action_cls = {"High":"action-high","Medium":"action-med","Low":"action-low"}[tier]
                action_txt = {
                    "High":   "🚨 <strong>High Priority:</strong> Send an early reminder 3+ days before and a warm personal check-in from the counselor. Offer virtual or phone session options.",
                    "Medium": "⚠️ <strong>Recommended:</strong> Send reminder 3 days before with a one-click reschedule link.",
                    "Low":    "✅ <strong>Standard:</strong> A routine reminder 1-2 days before is enough.",
                }[tier]
                st.markdown(f'<div class="{action_cls}"><p style="margin:0;font-size:0.85rem;color:#1C1917;line-height:1.6">{action_txt}</p></div>',
                            unsafe_allow_html=True)

                st.markdown("<div style='margin-top:16px'>", unsafe_allow_html=True)
                factors, oks = [], []
                if is_ex:                   factors.append("Exam week")
                if not reminder:            factors.append("No reminder scheduled")
                if hist_rate > 0.3:         factors.append(f"Prior no-show rate {hist_rate:.0%}")
                if is_bwx:                  factors.append(f"Bad weather ({weather})")
                if is_mf:                   factors.append(f"{dn} (high-risk day)")
                if is_edg:                  factors.append(f"Edge slot ({appt_time})")
                if appt_type=="Initial Intake": factors.append("Initial Intake visit")
                if year_s=="Freshman":      factors.append("Freshman student")
                if not factors:             oks.append("No significant risk factors")
                if reminder:                oks.append("Reminder scheduled")
                chips  = "".join(f'<span class="fc">⚠ {f}</span>' for f in factors)
                chips += "".join(f'<span class="fc fc-ok">✓ {f}</span>' for f in oks)
                st.markdown(
                    f'<p style="font-size:0.72rem;font-weight:700;color:#78716C;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:6px">Contributing Factors</p>{chips}',
                    unsafe_allow_html=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="pred-placeholder">
              <div style="font-size:3rem;margin-bottom:14px">🔮</div>
              <div style="font-size:1rem;font-weight:700;color:#57534E;margin-bottom:6px">
                Ready to Predict
              </div>
              <div style="font-size:0.8rem;color:#9C9289;max-width:260px;margin:0 auto;line-height:1.6">
                Fill in the appointment details on the left and click Predict Risk to get an instant risk score.
              </div>
            </div>""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer-note">
  UMD Counseling Center &nbsp;·&nbsp; No-Show Prediction System &nbsp;·&nbsp;
  Proof of Concept &nbsp;·&nbsp; Synthetic Pilot Data &nbsp;·&nbsp;
  For internal research use only &nbsp;·&nbsp; DATA759
</div>""", unsafe_allow_html=True)
