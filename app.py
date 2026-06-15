"""
Streamlit App — Adult Income Prediction
Run: streamlit run app.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_auc_score, classification_report, roc_curve
from sklearn.model_selection import train_test_split

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CensusSense · Income Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── App background ── */
[data-testid="stAppViewContainer"] {
    background: #0d0f14;
    min-height: 100vh;
}
[data-testid="stMain"] {
    background: transparent;
}
[data-testid="block-container"] {
    padding: 2rem 2.5rem 3rem;
}

/* ── Sidebar shell ── */
[data-testid="stSidebar"] {
    background: #13151c !important;
    border-right: 1px solid #1e2130 !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0; }
[data-testid="stSidebar"] * { color: #8b93a8 !important; }

/* ── Sidebar labels ── */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSlider label p,
[data-testid="stSidebar"] .stSelectbox label p,
[data-testid="stSidebar"] .stNumberInput label p {
    font-size: 0.68rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #4d566a !important;
    margin-bottom: 4px !important;
}

/* ── Selectbox ── */
[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
    background: #1a1d27 !important;
    border: 1px solid #2a2f42 !important;
    border-radius: 10px !important;
    padding: 4px 10px !important;
    transition: border-color 0.2s;
}
[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div:hover {
    border-color: #7c6af7 !important;
}
[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] span {
    color: #c8d0e0 !important;
    font-size: 0.88rem !important;
}
/* dropdown menu */
[data-baseweb="popover"] [data-baseweb="menu"] {
    background: #1e2130 !important;
    border: 1px solid #2a2f42 !important;
    border-radius: 10px !important;
}
[data-baseweb="popover"] [role="option"] {
    background: transparent !important;
    color: #8b93a8 !important;
    font-size: 0.88rem !important;
    padding: 8px 14px !important;
}
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [aria-selected="true"] {
    background: #252836 !important;
    color: #c8d0e0 !important;
}

/* ── Number input ── */
[data-testid="stSidebar"] .stNumberInput > div {
    background: #1a1d27 !important;
    border: 1px solid #2a2f42 !important;
    border-radius: 10px !important;
    overflow: hidden;
    transition: border-color 0.2s;
}
[data-testid="stSidebar"] .stNumberInput > div:focus-within {
    border-color: #7c6af7 !important;
}
[data-testid="stSidebar"] .stNumberInput input {
    background: transparent !important;
    border: none !important;
    color: #c8d0e0 !important;
    font-size: 0.88rem !important;
    font-family: 'DM Mono', monospace !important;
}
[data-testid="stSidebar"] .stNumberInput button {
    background: #252836 !important;
    border: none !important;
    color: #4d566a !important;
}
[data-testid="stSidebar"] .stNumberInput button:hover {
    background: #2a2f42 !important;
    color: #8b93a8 !important;
}

/* ── Slider ── */
[data-testid="stSidebar"] .stSlider [data-testid="stSlider"] > div {
    padding: 0 4px;
}
/* track background */
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] [role="progressbar"] {
    background: #2a2f42 !important;
    height: 4px !important;
    border-radius: 4px !important;
}
/* filled portion */
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] [role="progressbar"] > div {
    background: linear-gradient(90deg, #7c6af7, #5b4fcf) !important;
    border-radius: 4px !important;
}
/* thumb */
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] [role="slider"] {
    background: #7c6af7 !important;
    border: 2px solid #13151c !important;
    box-shadow: 0 0 0 3px rgba(124,106,247,0.25) !important;
    width: 16px !important;
    height: 16px !important;
    border-radius: 50% !important;
    top: -6px !important;
}
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] [role="slider"]:hover {
    box-shadow: 0 0 0 5px rgba(124,106,247,0.35) !important;
}
/* tick labels */
[data-testid="stSidebar"] .stSlider [data-testid="stTickBarMin"],
[data-testid="stSidebar"] .stSlider [data-testid="stTickBarMax"] {
    color: #4d566a !important;
    font-size: 0.68rem !important;
    font-family: 'DM Mono', monospace !important;
}

/* ── Tabs ── */
div[data-testid="stTabs"] [role="tablist"] {
    background: #13151c;
    border: 1px solid #1e2130;
    border-radius: 12px;
    padding: 5px;
    gap: 4px;
    margin-bottom: 1.75rem;
}
div[data-testid="stTabs"] button {
    border-radius: 8px !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    color: #4d566a !important;
    padding: 0.5rem 1.2rem !important;
    transition: all 0.2s;
}
div[data-testid="stTabs"] button:hover {
    color: #8b93a8 !important;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    background: linear-gradient(135deg, #7c6af7, #5b4fcf) !important;
    color: #fff !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 12px rgba(124,106,247,0.35) !important;
}

/* ── Predict button ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #7c6af7 0%, #5b4fcf 100%);
    color: #fff !important;
    border: none;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-weight: 600;
    font-size: 0.92rem;
    letter-spacing: 0.02em;
    box-shadow: 0 4px 18px rgba(124,106,247,0.35);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #8d7ef8 0%, #6c5fe0 100%);
    box-shadow: 0 6px 24px rgba(124,106,247,0.5);
    transform: translateY(-1px);
}

/* ── Dataframe tweaks ── */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #1e2130;
}
</style>
""", unsafe_allow_html=True)


# ── constants ──────────────────────────────────────────────────────────────────
MODEL_PATH = "models/lgbm_model.pkl"
DATA_PATH  = "data/adult.csv"

TOP_FEATURES = [
    'fnlwgt', 'age', 'marital.status_Married-civ-spouse', 'education.num',
    'hours.per.week', 'marital.status_Never-married', 'relationship_Own-child',
    'occupation_Exec-managerial', 'relationship_Not-in-family',
    'occupation_Other-service', 'workclass_Self-emp-inc',
    'relationship_Unmarried', 'sex', 'relationship_Wife',
    'occupation_Prof-specialty', 'occupation_Handlers-cleaners',
    'relationship_Other-relative', 'marital.status_Separated',
    'occupation_Machine-op-inspct', 'marital.status_Widowed',
]
LABEL_MAP = {0: "≤$50K", 1: ">$50K"}

CHART_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#8b93a8"),
)


# ── loaders ────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner=False)
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


# ── feature builder ────────────────────────────────────────────────────────────
def build_sample(age, edu, hours, fnlwgt, sex, marital, occupation, relationship, workclass):
    s = {f: 0 for f in TOP_FEATURES}
    s['age'] = age
    s['education.num'] = edu
    s['hours.per.week'] = hours
    s['fnlwgt'] = fnlwgt
    s['sex'] = 1 if sex == "Male" else 0

    marital_map = {
        "Married":       'marital.status_Married-civ-spouse',
        "Never-married": 'marital.status_Never-married',
        "Separated":     'marital.status_Separated',
        "Widowed":       'marital.status_Widowed',
    }
    if marital in marital_map:
        s[marital_map[marital]] = 1

    occ_map = {
        "Exec-managerial":   'occupation_Exec-managerial',
        "Prof-specialty":    'occupation_Prof-specialty',
        "Other-service":     'occupation_Other-service',
        "Handlers-cleaners": 'occupation_Handlers-cleaners',
        "Machine-op-inspct": 'occupation_Machine-op-inspct',
    }
    if occupation in occ_map:
        s[occ_map[occupation]] = 1

    rel_map = {
        "Own-child":      'relationship_Own-child',
        "Not-in-family":  'relationship_Not-in-family',
        "Unmarried":      'relationship_Unmarried',
        "Wife":           'relationship_Wife',
        "Other-relative": 'relationship_Other-relative',
    }
    if relationship in rel_map:
        s[rel_map[relationship]] = 1

    if workclass == "Self-emp-inc":
        s['workclass_Self-emp-inc'] = 1

    return s


# ── charts ─────────────────────────────────────────────────────────────────────
def gauge_chart(prob_high):
    color  = "#22d3a0" if prob_high >= 0.5 else "#f4655a"
    needle = round(prob_high * 100, 1)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=needle,
        number={"suffix": "%", "font": {"size": 42, "color": "#e2e8f0", "family": "DM Sans"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickcolor": "#252836",
                "tickfont": {"color": "#4d566a", "size": 11},
                "tickwidth": 1,
            },
            "bar": {"color": color, "thickness": 0.22},
            "bgcolor": "#1a1d27",
            "bordercolor": "#252836",
            "borderwidth": 1,
            "steps": [
                {"range": [0,  50], "color": "rgba(244,101,90,0.07)"},
                {"range": [50, 100], "color": "rgba(34,211,160,0.07)"},
            ],
            "threshold": {
                "line": {"color": "#4d566a", "width": 2},
                "thickness": 0.75,
                "value": 50,
            },
        },
        title={
            "text": "Probability · >$50K income",
            "font": {"color": "#4d566a", "size": 12, "family": "DM Sans"},
        },
    ))
    fig.update_layout(**CHART_THEME, height=270, margin=dict(t=80, b=0, l=30, r=30))
    return fig


def donut_chart(prob_low, prob_high):
    fig = go.Figure(go.Pie(
        values=[round(prob_low * 100, 1), round(prob_high * 100, 1)],
        labels=["≤$50K", ">$50K"],
        hole=0.70,
        marker_colors=["#f4655a", "#22d3a0"],
        marker=dict(line=dict(color="#0d0f14", width=3)),
        textinfo="label+percent",
        textfont=dict(size=12, color="#8b93a8", family="DM Sans"),
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig.update_layout(**CHART_THEME, height=240,
                      margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
    return fig


def confusion_fig(cm):
    labels = ["≤$50K", ">$50K"]
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=[f"Predicted · {l}" for l in labels],
        y=[f"Actual · {l}" for l in labels],
        colorscale=[[0, "#1a1d27"], [1, "#7c6af7"]],
        showscale=False,
        text=[[str(v) for v in row] for row in cm],
        texttemplate="%{text}",
        textfont={"size": 26, "color": "#e2e8f0", "family": "DM Mono"},
    ))
    fig.update_layout(
        **CHART_THEME, height=300,
        margin=dict(t=10, b=10, l=10, r=10),
        xaxis=dict(tickfont={"color": "#4d566a", "size": 12}),
        yaxis=dict(tickfont={"color": "#4d566a", "size": 12}),
    )
    return fig


def roc_fig(fpr, tpr, roc):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(fpr), y=list(tpr), mode="lines", fill="tozeroy",
        fillcolor="rgba(124,106,247,0.10)",
        line=dict(color="#7c6af7", width=2.5),
        name=f"AUC = {roc:.3f}",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(color="#252836", dash="dash", width=1.5),
        name="Random baseline",
    ))
    fig.update_layout(
        **CHART_THEME, height=290,
        margin=dict(t=20, b=40, l=50, r=20),
        xaxis=dict(
            title=dict(text="False Positive Rate", font=dict(color="#4d566a")),
            gridcolor="#1a1d27",
            tickfont={"color": "#4d566a", "size": 11},
        ),
        yaxis=dict(
            title=dict(text="True Positive Rate", font=dict(color="#4d566a")),
            gridcolor="#1a1d27",
            tickfont={"color": "#4d566a", "size": 11},
        ),
        legend=dict(
            font={"color": "#8b93a8", "size": 12},
            bgcolor="rgba(0,0,0,0)",
            x=0.55, y=0.1,
        ),
    )
    return fig


def whatif_fig(df):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="≤$50K", x=df["Scenario"],
        y=df["P(≤50K)"],
        marker_color="#f4655a",
        marker_line_width=0,
    ))
    fig.add_trace(go.Bar(
        name=">$50K", x=df["Scenario"],
        y=df["P(>$50K)"],
        marker_color="#22d3a0",
        marker_line_width=0,
    ))
    fig.update_layout(
        **CHART_THEME,
        barmode="stack",
        height=340,
        margin=dict(t=10, b=70, l=50, r=20),
        xaxis=dict(
            tickfont={"color": "#4d566a", "size": 11},
            tickangle=-30,
            gridcolor="#1a1d27",
        ),
        yaxis=dict(
            title=dict(text="Probability %", font=dict(color="#4d566a")),
            gridcolor="#1a1d27",
            tickfont={"color": "#4d566a", "size": 11},
        ),
        legend=dict(font={"color": "#8b93a8"}, bgcolor="rgba(0,0,0,0)"),
        bargap=0.25,
    )
    return fig


# ── reusable HTML helpers ──────────────────────────────────────────────────────
def card(content: str, extra_style: str = "") -> str:
    return f"""
    <div style="
        background:#13151c;
        border:1px solid #1e2130;
        border-radius:14px;
        padding:1.35rem 1.6rem 1rem;
        margin-bottom:1rem;
        {extra_style}
    ">{content}</div>
    """

def card_title(text: str) -> str:
    return f"""
    <p style="
        font-size:0.72rem;font-weight:600;
        color:#4d566a;text-transform:uppercase;
        letter-spacing:0.1em;margin:0 0 0.85rem;
    ">{text}</p>
    """


# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="
        padding:1.6rem 1.2rem 1.4rem;
        border-bottom:1px solid #1e2130;
        margin-bottom:1.2rem;
    ">
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:4px;">
            <div style="
                width:38px;height:38px;border-radius:11px;
                background:linear-gradient(135deg,#7c6af7,#5b4fcf);
                display:flex;align-items:center;justify-content:center;
                font-size:1.1rem;flex-shrink:0;
                box-shadow:0 4px 14px rgba(124,106,247,0.35);
            ">◈</div>
            <div>
                <div style="font-size:1.1rem;font-weight:800;color:#e2e8f0!important;
                    letter-spacing:-0.02em;">CensusSense</div>
                <div style="font-size:0.67rem;color:#4d566a!important;
                    margin-top:2px;letter-spacing:0.06em;text-transform:uppercase;">
                    Income Intelligence
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""<p style="font-size:0.68rem;font-weight:700;color:#4d566a;
        text-transform:uppercase;letter-spacing:0.12em;margin:0 0 0.5rem;">
        👤 Personal Profile</p>""", unsafe_allow_html=True)

    age     = st.slider("Age", 18, 90, 38)
    sex     = st.selectbox("Sex", ["Male", "Female"])
    edu     = st.slider("Education level (years)", 1, 16, 13,
                        help="1 = No schooling · 16 = Doctorate")
    marital = st.selectbox("Marital status",
                ["Married", "Never-married", "Divorced", "Separated", "Widowed"])

    st.markdown("<hr style='border:none;border-top:1px solid #1e2130;margin:1rem 0;'>",
                unsafe_allow_html=True)

    st.markdown("""<p style="font-size:0.68rem;font-weight:700;color:#4d566a;
        text-transform:uppercase;letter-spacing:0.12em;margin:0 0 0.5rem;">
        💼 Work Details</p>""", unsafe_allow_html=True)

    occupation   = st.selectbox("Occupation",
                    ["Exec-managerial", "Prof-specialty", "Other-service",
                     "Handlers-cleaners", "Machine-op-inspct", "Other"])
    workclass    = st.selectbox("Workclass",
                    ["Private", "Self-emp-inc", "Gov", "Other"])
    relationship = st.selectbox("Relationship",
                    ["Husband", "Wife", "Own-child", "Not-in-family",
                     "Unmarried", "Other-relative"])
    hours        = st.slider("Hours / week", 1, 99, 40)
    fnlwgt       = st.number_input("Census weight (fnlwgt)",
                    10000, 1500000, 189778, step=1000)

    st.markdown("<hr style='border:none;border-top:1px solid #1e2130;margin:1rem 0;'>",
                unsafe_allow_html=True)
    predict_btn = st.button("🔮  Run Prediction")


# ── load resources ─────────────────────────────────────────────────────────────
model  = load_model()
raw_df = load_data()

# ── page header ────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom:1.75rem;">
    <h1 style="
        font-size:1.55rem;font-weight:700;
        color:#e2e8f0;margin:0 0 4px;line-height:1.2;
    ">Income Prediction Dashboard</h1>
    <p style="font-size:0.82rem;color:#4d566a;margin:0;">
        Adult Census Income · UCI Dataset
    </p>
</div>
""", unsafe_allow_html=True)

# ── tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮  Prediction", "📊  Model Evaluation", "🔄  What-If Analysis"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if model is None:
        st.warning("⚠️ No trained model found. Run `python train.py --data data/adult.csv` first.")

    elif predict_btn:
        sample = build_sample(age, edu, hours, fnlwgt, sex,
                               marital, occupation, relationship, workclass)
        df_in  = pd.DataFrame([sample])
        prob   = model.predict_proba(df_in)[0]
        pred   = int(model.predict(df_in)[0])
        label  = LABEL_MAP[pred]
        conf   = max(prob) * 100

        is_high  = pred == 1
        accent   = "#22d3a0" if is_high else "#f4655a"
        icon     = "↑" if is_high else "↓"
        verdict  = "Above" if is_high else "Below"

        left, right = st.columns([1, 1.5], gap="large")

        with left:
            # ── result card ──
            icon_bg   = "rgba(34,211,160,0.12)" if is_high else "rgba(244,101,90,0.12)"
            p_low_str = f"{prob[0]*100:.1f}%"
            p_hi_str  = f"{prob[1]*100:.1f}%"
            conf_str  = f"{conf:.1f}%"
            st.markdown(
                f"""<div style="background:#13151c;border:1px solid #1e2130;
                border-radius:16px;padding:2rem 1.75rem 1.5rem;text-align:center;
                border-top:3px solid {accent};margin-bottom:1rem;">
                  <div style="display:inline-flex;align-items:center;justify-content:center;
                    width:52px;height:52px;border-radius:50%;background:{icon_bg};
                    margin-bottom:1rem;">
                    <span style="font-size:1.5rem;">{icon}</span>
                  </div>
                  <div style="font-size:0.7rem;font-weight:600;color:#4d566a;
                    text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px;">
                    Predicted Annual Income
                  </div>
                  <div style="font-size:2.6rem;font-weight:700;color:{accent};
                    line-height:1;margin-bottom:8px;font-family:DM Mono,monospace;">
                    {label}
                  </div>
                  <div style="font-size:0.8rem;color:#4d566a;">
                    {verdict} &#36;50K threshold &nbsp;&middot;&nbsp;
                    <strong style="color:#8b93a8;">{conf_str} confidence</strong>
                  </div>
                  <div style="display:flex;gap:10px;margin-top:1.25rem;">
                    <div style="flex:1;background:#1a1d27;border:1px solid #252836;
                      border-radius:10px;padding:0.85rem 0.5rem;">
                      <div style="font-size:0.65rem;font-weight:600;color:#4d566a;
                        text-transform:uppercase;letter-spacing:0.08em;">&#8804; &#36;50K</div>
                      <div style="font-size:1.55rem;font-weight:700;color:#f4655a;
                        margin-top:2px;font-family:DM Mono,monospace;">{p_low_str}</div>
                    </div>
                    <div style="flex:1;background:#1a1d27;border:1px solid #252836;
                      border-radius:10px;padding:0.85rem 0.5rem;">
                      <div style="font-size:0.65rem;font-weight:600;color:#4d566a;
                        text-transform:uppercase;letter-spacing:0.08em;">&gt; &#36;50K</div>
                      <div style="font-size:1.55rem;font-weight:700;color:#22d3a0;
                        margin-top:2px;font-family:DM Mono,monospace;">{p_hi_str}</div>
                    </div>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

            # ── profile summary card ──
            edu_labels = {
                1:"No schooling", 4:"Middle school", 8:"High school",
                10:"Some college", 12:"Associate's", 13:"Bachelor's",
                14:"Master's", 16:"Doctorate"
            }
            edu_label = edu_labels.get(edu, f"{edu} yrs")

            rows_html = "".join([
                f"""<tr>
                    <td style="padding:6px 0;color:#4d566a;font-size:0.8rem;">{k}</td>
                    <td style="text-align:right;font-weight:600;color:#c8d0e0;
                        font-size:0.8rem;">{v}</td>
                </tr>"""
                for k, v in [
                    ("Age", f"{age} yrs"),
                    ("Sex", sex),
                    ("Education", edu_label),
                    ("Marital", marital),
                    ("Occupation", occupation),
                    ("Hours / week", f"{hours} hrs"),
                    ("Workclass", workclass),
                ]
            ])

            st.markdown(card(
                card_title("📋 Profile Summary") +
                f'<table style="width:100%;border-collapse:collapse;">{rows_html}</table>'
            ), unsafe_allow_html=True)

        with right:
            st.markdown("""
            <div style="background:#13151c;border:1px solid #1e2130;
                border-radius:14px;padding:1.1rem 1.4rem 0.4rem;margin-bottom:0.5rem;">
                <p style="font-size:0.72rem;font-weight:600;color:#4d566a;
                    text-transform:uppercase;letter-spacing:0.1em;margin:0;">
                    Income Probability Gauge
                </p>
            </div>""", unsafe_allow_html=True)
            st.plotly_chart(gauge_chart(prob[1]), width='stretch')

            st.markdown("""
            <div style="background:#13151c;border:1px solid #1e2130;
                border-radius:14px;padding:1.1rem 1.4rem 0.4rem;margin-bottom:0.5rem;">
                <p style="font-size:0.72rem;font-weight:600;color:#4d566a;
                    text-transform:uppercase;letter-spacing:0.1em;margin:0;">
                    Class Distribution
                </p>
            </div>""", unsafe_allow_html=True)
            st.plotly_chart(donut_chart(prob[0], prob[1]), width='stretch')

    else:
        st.markdown("""
        <div style="
            background:#13151c;
            border:2px dashed #1e2130;
            border-radius:16px;
            padding:4rem 2rem;
            text-align:center;
        ">
            <div style="font-size:2.5rem;margin-bottom:1rem;">👈</div>
            <p style="font-size:1rem;color:#4d566a;margin:0;">
                Set the profile in the sidebar<br>
                and click <strong style="color:#7c6af7;">Run Prediction</strong> to see results.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if model is None:
        st.warning("⚠️ No trained model found.")
    elif raw_df is None:
        st.warning("⚠️ Dataset not found at `data/adult.csv`.")
    else:
        with st.spinner("Evaluating on test set …"):
            from src.preprocess import preprocess
            X, y = preprocess(DATA_PATH)
            _, X_te, _, y_te = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y)
            feat_cols = [c for c in TOP_FEATURES if c in X_te.columns]
            X_te_top  = X_te[feat_cols]
            y_pred    = model.predict(X_te_top)
            y_proba   = model.predict_proba(X_te_top)[:, 1]
            roc       = roc_auc_score(y_te, y_proba)
            cm        = confusion_matrix(y_te, y_pred)
            report    = classification_report(y_te, y_pred, output_dict=True)

        class_keys = [k for k in report if k not in ('accuracy', 'macro avg', 'weighted avg')]
        key_neg, key_pos = class_keys[0], class_keys[1]

        # ── KPI strip ──
        kpis = [
            ("#7c6af7", "ROC-AUC",      f"{roc:.3f}",                         "Area under curve"),
            ("#22d3a0", "Accuracy",      f"{report['accuracy']*100:.1f}%",     "Overall correct"),
            ("#3b82f6", "F1 · >$50K",   f"{report[key_pos]['f1-score']:.3f}", "Minority class"),
            ("#f59e0b", "Recall · >$50K",f"{report[key_pos]['recall']:.3f}",  "Sensitivity"),
        ]
        cols_kpi = st.columns(4, gap="medium")
        for col, (color, lbl, val, sub) in zip(cols_kpi, kpis):
            with col:
                st.markdown(f"""
                <div style="
                    background:#13151c;border:1px solid #1e2130;
                    border-radius:14px;padding:1.2rem 1.4rem;
                    border-top:3px solid {color};
                ">
                    <div style="font-size:0.68rem;font-weight:600;color:#4d566a;
                        text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">{lbl}</div>
                    <div style="font-size:2rem;font-weight:700;color:#e2e8f0;
                        line-height:1;font-family:'DM Mono',monospace;">{val}</div>
                    <div style="font-size:0.72rem;color:#4d566a;margin-top:6px;">{sub}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)

        col_cm, col_roc = st.columns(2, gap="large")

        with col_cm:
            st.markdown("""<div style="background:#13151c;border:1px solid #1e2130;
                border-radius:14px;padding:1.1rem 1.4rem 0.4rem;margin-bottom:0.5rem;">
                <p style="font-size:0.72rem;font-weight:600;color:#4d566a;
                text-transform:uppercase;letter-spacing:0.1em;margin:0;">Confusion Matrix</p>
            </div>""", unsafe_allow_html=True)
            st.plotly_chart(confusion_fig(cm), width='stretch')

        with col_roc:
            fpr, tpr, _ = roc_curve(y_te, y_proba)
            st.markdown("""<div style="background:#13151c;border:1px solid #1e2130;
                border-radius:14px;padding:1.1rem 1.4rem 0.4rem;margin-bottom:0.5rem;">
                <p style="font-size:0.72rem;font-weight:600;color:#4d566a;
                text-transform:uppercase;letter-spacing:0.1em;margin:0;">ROC Curve</p>
            </div>""", unsafe_allow_html=True)
            st.plotly_chart(roc_fig(fpr, tpr, roc), width='stretch')

        # ── classification report table ──
        rows_data = []
        for k, lbl in [(key_neg, "≤$50K"), (key_pos, ">$50K")]:
            r = report[k]
            rows_data.append({
                "Class":     lbl,
                "Precision": f"{r['precision']:.3f}",
                "Recall":    f"{r['recall']:.3f}",
                "F1-Score":  f"{r['f1-score']:.3f}",
                "Support":   f"{int(r['support']):,}",
            })
        st.markdown("""<div style="background:#13151c;border:1px solid #1e2130;
            border-radius:14px;padding:1.1rem 1.4rem 0.4rem;margin-bottom:0.5rem;">
            <p style="font-size:0.72rem;font-weight:600;color:#4d566a;
            text-transform:uppercase;letter-spacing:0.1em;margin:0;">Classification Report</p>
        </div>""", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows_data), width='stretch', hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — WHAT-IF ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    if model is None:
        st.warning("⚠️ No trained model found.")
    else:
        base = build_sample(age, edu, hours, fnlwgt, sex,
                             marital, occupation, relationship, workclass)

        SCENARIOS = [
            ("Base case",       {}),
            ("60 hrs/week",     {"hours.per.week": 60}),
            ("80 hrs/week",     {"hours.per.week": 80}),
            (f"Edu +3 yrs",     {"education.num": min(16, edu + 3)}),
            ("Exec-managerial", {
                "occupation_Exec-managerial":   1,
                "occupation_Prof-specialty":    0,
                "occupation_Other-service":     0,
                "occupation_Handlers-cleaners": 0,
                "occupation_Machine-op-inspct": 0,
            }),
            ("Prof-specialty",  {
                "occupation_Prof-specialty":    1,
                "occupation_Exec-managerial":   0,
                "occupation_Other-service":     0,
                "occupation_Handlers-cleaners": 0,
                "occupation_Machine-op-inspct": 0,
            }),
            ("Married",         {
                "marital.status_Married-civ-spouse": 1,
                "marital.status_Never-married":      0,
                "marital.status_Separated":          0,
                "marital.status_Widowed":            0,
            }),
            ("Self-employed",   {"workclass_Self-emp-inc": 1}),
        ]

        scenario_rows = []
        for lbl, overrides in SCENARIOS:
            s    = {**base, **overrides}
            prob = model.predict_proba(pd.DataFrame([s]))[0]
            pred = int(model.predict(pd.DataFrame([s]))[0])
            scenario_rows.append({
                "Scenario":  lbl,
                "Prediction": LABEL_MAP[pred],
                "P(≤50K)":   round(prob[0] * 100, 1),
                "P(>$50K)":  round(prob[1] * 100, 1),
            })
        wi_df = pd.DataFrame(scenario_rows)

        st.markdown("""<div style="background:#13151c;border:1px solid #1e2130;
            border-radius:14px;padding:1.1rem 1.4rem 0.4rem;margin-bottom:0.5rem;">
            <p style="font-size:0.72rem;font-weight:600;color:#4d566a;
            text-transform:uppercase;letter-spacing:0.1em;margin:0;">
            Scenario Comparison — Stacked Probability</p>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(whatif_fig(wi_df), width='stretch')

        # ── inline delta chips ──
        base_p_high = wi_df.iloc[0]["P(>$50K)"]
        chips_html  = ""
        for _, row in wi_df.iterrows():
            delta     = row["P(>$50K)"] - base_p_high
            is_pos    = delta >= 0
            chip_col  = "#22d3a0" if is_pos else "#f4655a"
            sign      = "+" if is_pos else ""
            chips_html += f"""
            <div style="
                background:#1a1d27;border:1px solid #252836;
                border-radius:10px;padding:0.75rem 1rem;
            ">
                <div style="font-size:0.7rem;color:#4d566a;font-weight:600;
                    text-transform:uppercase;letter-spacing:0.07em;
                    margin-bottom:4px;">{row['Scenario']}</div>
                <div style="font-size:1.1rem;font-weight:700;
                    color:#e2e8f0;font-family:'DM Mono',monospace;">
                    {row["P(>$50K)"]}%
                </div>
                <div style="font-size:0.75rem;font-weight:600;color:{chip_col};margin-top:2px;">
                    {sign}{delta:.1f}% vs base
                </div>
            </div>"""

        st.markdown(card(
            card_title("Delta vs Base Case — P(>$50K)") +
            f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;">{chips_html}</div>'
        ), unsafe_allow_html=True)

        # ── results table ──
        st.markdown("""<div style="background:#13151c;border:1px solid #1e2130;
            border-radius:14px;padding:1.1rem 1.4rem 0.4rem;margin-bottom:0.5rem;">
            <p style="font-size:0.72rem;font-weight:600;color:#4d566a;
            text-transform:uppercase;letter-spacing:0.1em;margin:0;">Full Results Table</p>
        </div>""", unsafe_allow_html=True)
        def color_pred(val):
            return (
                "color:#22d3a0;font-weight:600" if val == ">$50K"
                else "color:#f4655a;font-weight:600"
            )
        st.dataframe(
            wi_df.style.map(color_pred, subset=["Prediction"]),
            width='stretch',
            hide_index=True,
        )