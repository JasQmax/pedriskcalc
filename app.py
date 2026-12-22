import re
import textwrap

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
import shap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

st.set_page_config(page_title="Pediatric Risk Assessment", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
      #MainMenu, footer {visibility: hidden;}
      .block-container {padding-top: 1.2rem; max-width: 1200px;}
      .app-header {
        background-image:
          url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='48' height='48' viewBox='0 0 48 48'%3E%3Cpath d='M22 18h4v4h4v4h-4v4h-4v-4h-4v-4h4z' fill='%23ffffff' fill-opacity='0.07'/%3E%3C/svg%3E"),
          radial-gradient(circle at 90% 20%, rgba(255,255,255,0.18) 0%, rgba(255,255,255,0) 45%),
          linear-gradient(120deg, #0a2e5c 0%, #1565c0 45%, #42a5f5 100%);
        color: white; padding: 26px 30px; border-radius: 14px; margin-bottom: 18px;
        box-shadow: 0 4px 14px rgba(21,101,192,0.30);
      }
      .app-header h1 {color: white; margin: 0; font-size: 1.75rem; font-weight: 700;}
      .app-header p {color: #d6e8fb; margin: 4px 0 0 0; font-size: 0.95rem;}
      .section-title {
        color: #0d47a1; font-weight: 700; font-size: 1.05rem;
        border-bottom: 2px solid #bbd6f2; padding-bottom: 6px; margin-bottom: 12px;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff; border-radius: 12px;
        border: 1px solid #bcd3ea; box-shadow: 0 2px 8px rgba(21,101,192,0.10);
      }
      div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #1565c0, #1e88e5); border: none;
        border-radius: 8px; padding: 0.7rem 2rem; font-weight: 600; font-size: 1.05rem;
      }
      div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #0d47a1, #1565c0);
      }

      .st-key-labs_normal_btn button {
        background: #e8f5e9; border: 1px solid #2e7d32; border-radius: 8px; font-weight: 600;
      }
      .st-key-labs_normal_btn button p {color: #2e7d32;}
      .st-key-labs_normal_btn button:hover {background: #2e7d32;}
      .st-key-labs_normal_btn button:hover p {color: #ffffff;}

      .st-key-all_no_btn button {
        background: #e3f2fd; border: 1px solid #1565c0; border-radius: 8px; font-weight: 600;
      }
      .st-key-all_no_btn button p {color: #1565c0;}
      .st-key-all_no_btn button:hover {background: #1565c0;}
      .st-key-all_no_btn button:hover p {color: #ffffff;}

      [class*="st-key-reset_"] button {
        background: #ffffff; border: 1px solid #c62828; border-radius: 8px; font-weight: 600;
      }
      [class*="st-key-reset_"] button p {color: #c62828;}
      [class*="st-key-reset_"] button:hover {background: #c62828;}
      [class*="st-key-reset_"] button:hover p {color: #ffffff;}

      .st-key-clear_all_btn button {
        background: #455a64; border: none; border-radius: 8px; font-weight: 600;
        padding: 0.7rem 1.4rem;
      }
      .st-key-clear_all_btn button p {color: #ffffff; font-size: 1.05rem;}
      .st-key-clear_all_btn button:hover {background: #263238;}

      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a2e5c 0%, #1565c0 60%, #42a5f5 100%);
      }
      section[data-testid="stSidebar"] * {color: #ffffff;}
      .sb-brand {font-size: 1.25rem; font-weight: 700; margin-bottom: 2px;}
      .sb-sub {font-size: 0.8rem; color: #d6e8fb !important; margin-bottom: 14px;}
      .sb-header {display: flex; align-items: center; gap: 12px; margin-bottom: 14px;}
      .sb-icon {
        width: 46px; height: 46px; border-radius: 50%; flex-shrink: 0;
        background: rgba(255,255,255,0.18); border: 2px solid rgba(255,255,255,0.45);
        display: flex; align-items: center; justify-content: center; font-size: 1.6rem;
      }
      .sb-card {
        background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.25);
        border-radius: 10px; padding: 10px 14px; margin-bottom: 10px;
      }
      .sb-label {font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.8px;
                 color: #cfe4fa !important;}
      .sb-value {font-size: 1.15rem; font-weight: 700;}
      .sb-credit {font-size: 0.75rem; color: #d6e8fb !important; text-align: center;
                  margin-top: 18px; border-top: 1px solid rgba(255,255,255,0.25);
                  padding-top: 10px;}
      .disclaimer {color: #6b7c8c; font-size: 0.8rem; margin-top: 24px; text-align: center;}

      [data-testid="stMain"], section.main, html {scroll-behavior: smooth;}
      .jump-btns {display: none;}
      @media (max-width: 768px) {
        .jump-btns {
          display: flex; flex-direction: column; gap: 10px;
          position: fixed; right: 14px; bottom: 90px; z-index: 9999;
          opacity: 0; pointer-events: none; transition: opacity 0.4s ease;
        }
        .jump-btns.active {opacity: 1; pointer-events: auto;}
        .jump-btns a {
          width: 46px; height: 46px; border-radius: 50%;
          background: linear-gradient(135deg, #1565c0, #42a5f5);
          color: #ffffff !important; text-decoration: none !important;
          display: flex; align-items: center; justify-content: center;
          font-size: 1.3rem; font-weight: 700;
          box-shadow: 0 3px 10px rgba(21,101,192,0.45);
        }
        .jump-btns a:active {transform: scale(0.94);}
      }

      @media (max-width: 640px) {
        .block-container {padding: 0.8rem 0.7rem 5rem 0.7rem;}
        .app-header {padding: 16px 16px; border-radius: 10px;}
        .app-header h1 {font-size: 1.2rem;}
        .app-header p {font-size: 0.82rem;}
        .section-title {font-size: 1rem;}
        div.stButton > button {width: 100%; min-height: 2.9rem;}
        div[data-testid="stSelectbox"], div[data-testid="stNumberInput"] {margin-bottom: 2px;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div id="page-top"></div>', unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    return joblib.load("pediatric_risk_model_v1.joblib")


bundle = load_bundle()
model = bundle["model_pipeline"]
low_t = float(bundle["low_threshold"])
high_t = float(bundle["high_threshold"])
pre = model.named_steps["preprocessor"]
raw_cols = list(pre.feature_names_in_)

LABELS = {
    "Age_days_": "Age (days)",
    "Dosing_Weight": "Dosing weight (kg)",
    "gender": "Sex",
    "Episode": "Episode number",
    "magnitude": "Procedure magnitude",
    "Emergency": "Emergency procedure",
    "Cardiac_surgery": "Cardiac surgery",
    "PRAm_Critically_ill": "Critically ill (PRAm)",
    "Hb_Status": "Haemoglobin",
    "APTT_Status": "APTT",
    "INR_Status": "INR",
    "Platelet_Status": "Platelet count",
    "pH_Status": "pH (blood gas)",
    "BE_Status": "Base excess",
    "RF_URTI_Chest_infectio": "URTI / Chest infection",
    "RF_Obstructive_Sleep_Apnea_Snoring": "Obstructive sleep apnoea / snoring",
    "RF_Autistic_Spectrum_Disorder": "Autism spectrum disorder",
    "RF_Cancer": "Cancer",
    "RF_Pre_ANA_IEM": "Inborn error of metabolism",
    "RF_Impaired_conscious_state_GCS_13_": "Impaired consciousness (GCS < 13)",
    "RF_Asthma": "Asthma",
    "RF_Congenital_Heart_Disease": "Congenital heart disease",
    "RF_Epilepsy": "Epilepsy",
    "RF_Renal_Impairment": "Renal impairment",
    "RF_Preterm": "Preterm birth",
    "RF_Preterm_borned_at_weeks_": "Gestational age at birth (weeks)",
    "RF_Congenital_anomalies_handicap": "Congenital anomalies / handicap",
    "RF_Parental_smoking_history": "Parental smoking",
    "RF_Atopy": "Atopy",
    "RF_Developmental_delay": "Developmental delay",
    "RF_Neuromuscular_disorder": "Neuromuscular disorder",
    "RF_Liver_impairment": "Liver impairment",
}

YES_NO = {
    "Emergency", "Cardiac_surgery", "PRAm_Critically_ill",
    "RF_URTI_Chest_infectio", "RF_Obstructive_Sleep_Apnea_Snoring",
    "RF_Autistic_Spectrum_Disorder", "RF_Cancer", "RF_Pre_ANA_IEM",
    "RF_Impaired_conscious_state_GCS_13_", "RF_Asthma",
    "RF_Congenital_Heart_Disease", "RF_Epilepsy", "RF_Renal_Impairment",
    "RF_Preterm", "RF_Congenital_anomalies_handicap",
    "RF_Parental_smoking_history", "RF_Atopy", "RF_Developmental_delay",
    "RF_Neuromuscular_disorder", "RF_Liver_impairment",
}

STATUS_COLS = {"Hb_Status", "APTT_Status", "INR_Status",
               "Platelet_Status", "pH_Status", "BE_Status"}

# Add reference ranges later. Example:
# STATUS_HELP = "Abnormal = outside the age-specific reference range used in model training."
STATUS_HELP = ""

YES_WORDS = ("1", "1.0", "yes", "y", "true")
NO_WORDS = ("0", "0.0", "no", "n", "false")
MAGNITUDE_OPTIONS = ["minor", "intermediate", "major", "ultra major"]
REQUIRED = ("Age_days_", "Dosing_Weight", "magnitude")

NUMERIC = {
    "Age_days_": dict(min_value=0.0, max_value=6600.0, step=1.0, fmt="%.0f"),
    "Dosing_Weight": dict(min_value=0.3, max_value=150.0, step=0.1, fmt="%.1f"),
    "RF_Preterm_borned_at_weeks_": dict(min_value=22.0, max_value=42.0, step=1.0, fmt="%.0f"),
    "Episode": dict(min_value=0.0, max_value=100.0, step=1.0, fmt="%.0f"),
}

SECTIONS = [
    ("Patient", ["Age_days_", "Dosing_Weight", "gender", "Episode",
                 "RF_Preterm", "RF_Preterm_borned_at_weeks_"]),
    ("Procedure and clinical state", ["Emergency", "Cardiac_surgery", "magnitude",
                                      "PRAm_Critically_ill",
                                      "RF_Impaired_conscious_state_GCS_13_"]),
    ("Pre-operative laboratory results", ["Hb_Status", "Platelet_Status",
                                          "APTT_Status", "INR_Status",
                                          "pH_Status", "BE_Status"]),
    ("Medical history and risk factors", [
        "RF_Congenital_Heart_Disease", "RF_Congenital_anomalies_handicap",
        "RF_Asthma", "RF_URTI_Chest_infectio", "RF_Atopy",
        "RF_Obstructive_Sleep_Apnea_Snoring", "RF_Epilepsy",
        "RF_Neuromuscular_disorder", "RF_Developmental_delay",
        "RF_Autistic_Spectrum_Disorder", "RF_Renal_Impairment",
        "RF_Liver_impairment", "RF_Cancer", "RF_Pre_ANA_IEM",
        "RF_Parental_smoking_history"]),
]


def find_col(*groups):
    for keys in groups:
        for c in raw_cols:
            if all(k in c.lower() for k in keys):
                return c
    return None


ALIAS = {
    "RF_URTI_Chest_infectio": find_col(("urti",)),
    "Age_days_": next((c for c in raw_cols if c.lower().startswith("age")), None),
    "RF_Preterm_borned_at_weeks_": find_col(("preterm", "week"), ("gestation",), ("weeks",)),
    "RF_Impaired_conscious_state_GCS_13_": find_col(("gcs",), ("conscious",)),
    "magnitude": find_col(("magnitude",)),
}
MAG_COL = ALIAS["magnitude"]

for canon, actual in ALIAS.items():
    if not actual or actual == canon:
        continue
    LABELS[actual] = LABELS.get(canon, canon)
    if canon in YES_NO:
        YES_NO.add(actual)
    if canon in NUMERIC:
        NUMERIC[actual] = NUMERIC[canon]
    SECTIONS = [(t, [actual if c == canon else c for c in cs]) for t, cs in SECTIONS]
    REQUIRED = tuple(actual if c == canon else c for c in REQUIRED)


def label(c):
    return LABELS.get(c, c.replace("_", " ").strip())


def categories_for(col_names, trans):
    steps = trans.steps if isinstance(trans, Pipeline) else [("t", trans)]
    for _, s in steps:
        if isinstance(s, (OneHotEncoder, OrdinalEncoder)):
            return dict(zip(col_names, [list(c) for c in s.categories_]))
    return {}


cat_options = {}
for _, trans, cols in pre.transformers_:
    if isinstance(trans, str) or not isinstance(cols, (list, tuple, np.ndarray, pd.Index)):
        continue
    cat_options.update(categories_for(list(cols), trans))


def status_name(opt):
    if opt in (0, 0.0, "0"):
        return "Normal"
    if opt in (1, 1.0, "1"):
        return "Abnormal"
    return str(opt)


def status_options(col):
    opts = list(cat_options[col])
    for o in opts:
        if str(o).strip().lower() in ("unknown", "not done", "missing", "nan"):
            return opts, o
    return opts + ["Unknown"], "Unknown"


def default_for(col):
    if col in STATUS_COLS:
        if col in cat_options:
            return status_options(col)[1]
        return "Unknown"
    if col in YES_NO:
        return "Unknown"
    if col == MAG_COL:
        return None
    if col in cat_options:
        return cat_options[col][0]
    return None


def render_input(col):
    lab = label(col)

    if col in STATUS_COLS:
        if col in cat_options:
            shown, unk = status_options(col)
            choice = st.selectbox(lab, shown, index=shown.index(unk),
                                  format_func=status_name,
                                  key=col, help=STATUS_HELP or None)
            return np.nan if choice == "Unknown" else choice
        choice = st.selectbox(lab, ["Unknown", "Normal", "Abnormal"],
                              key=col, help=STATUS_HELP or None)
        return {"Normal": 0.0, "Abnormal": 1.0, "Unknown": np.nan}[choice]

    if col in YES_NO:
        choice = st.selectbox(lab, ["Unknown", "No", "Yes"], key=col)
        if choice == "Unknown":
            return np.nan
        if col in cat_options:
            words = YES_WORDS if choice == "Yes" else NO_WORDS
            for o in cat_options[col]:
                if str(o).strip().lower() in words:
                    return o
        return 1.0 if choice == "Yes" else 0.0

    if col == MAG_COL:
        opts = list(cat_options.get(MAG_COL, MAGNITUDE_OPTIONS))
        choice = st.selectbox(lab, opts, index=None, placeholder="Select magnitude",
                              format_func=lambda o: str(o).capitalize(), key=col)
        return np.nan if choice is None else choice

    if col in cat_options:
        return st.selectbox(lab, cat_options[col], key=col)

    cfg = NUMERIC.get(col, {})
    v = st.number_input(
        lab, value=None, key=col,
        min_value=cfg.get("min_value"), max_value=cfg.get("max_value"),
        step=cfg.get("step"), format=cfg.get("fmt"),
        placeholder="Leave empty if unknown")
    return np.nan if v is None else float(v)


def fmt_val(col, v):
    if pd.isna(v):
        return "unknown"
    if col in YES_NO:
        return "Yes" if str(v).strip().lower() in YES_WORDS else "No"
    if col in STATUS_COLS:
        return status_name(v)
    if isinstance(v, (int, float, np.floating)):
        return f"{v:g}"
    return str(v)


def match_raw(n):
    cands = [c for c in raw_cols if n == c or n.startswith(c + "_")]
    return max(cands, key=len) if cands else None


def pretty_name(n, X_row):
    n = re.sub(r"^(num|cat|remainder)_{1,2}", "", n)
    raw = match_raw(n)
    if raw is None:
        return label(n)
    if n == raw:
        return f"{label(raw)} = {fmt_val(raw, X_row[raw])}"
    return f"{label(raw)}: {n[len(raw) + 1:]}"


def shap_chart(feature_names, shap_values, X_row, top_n=8):
    df = pd.DataFrame({"name": [textwrap.fill(pretty_name(n, X_row), 28) for n in feature_names],
                       "val": shap_values})
    df["abs"] = df["val"].abs()
    df = df.sort_values("abs", ascending=False)
    top, rest = df.head(top_n), df.iloc[top_n:]
    if len(rest):
        top = pd.concat([top, pd.DataFrame({"name": [f"All other factors ({len(rest)})"],
                                            "val": [rest["val"].sum()]})])
    top = top.iloc[::-1]
    colors = ["#d1495b" if v > 0 else "#2e86ab" for v in top["val"]]

    fig, ax = plt.subplots(figsize=(7, 0.62 * len(top) + 1.5))
    ax.barh(top["name"], top["val"], color=colors, height=0.65)
    span = max(top["val"].abs().max(), 1e-6)
    for y, v in enumerate(top["val"]):
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), y, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="#444", linewidth=0.8)
    ax.set_xlim(-span * 1.25, span * 1.25)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("Effect on predicted risk (log-odds)   ◀ lowers risk | raises risk ▶")
    fig.tight_layout()
    return fig


def risk_banner(prob):
    pct = prob * 100
    low_pct, high_pct = low_t * 100, high_t * 100

    if prob >= high_t:
        bg, border, title, icon = "#fdecea", "#c62828", "HIGH RISK", "🚨"
        rng = f"≥ {high_pct:.2f}%"
        msg = ("The patient is at nearly 9 times the baseline population risk. "
               "This indicates severe instability (e.g., severe physiological derangements, "
               "complex cardiac surgery, high developmental/fragility factors) requiring "
               "immediate clinical intervention or escalation.")
    elif prob >= low_t:
        bg, border, title, icon = "#fff4e0", "#e69500", "MODERATE RISK", "⚠️"
        rng = f"{low_pct:.2f}% to {high_pct:.2f}%"
        msg = ("The patient exceeds the optimal screening threshold. This catches ~92% of "
               "all potential mortalities. It serves as a warning for nurses and clinicians "
               "to double-check vital signs, lab trends, and recovery plans.")
    else:
        bg, border, title, icon = "#e8f5e9", "#2e7d32", "LOW RISK", "✅"
        rng = f"< {low_pct:.2f}%"
        msg = ("The patient is below the optimal sensitivity threshold. "
               "The model does not flag them.")

    st.markdown(
        f"""
        <div style="background:{bg}; border-left:10px solid {border};
                    border-radius:8px; padding:18px 22px; margin:10px 0 18px 0;">
          <div style="color:{border}; font-weight:700; font-size:1.15rem; letter-spacing:0.5px;">
            <span style="font-size:1.5rem; vertical-align:middle; margin-right:8px;">{icon}</span>{title} ({rng})
          </div>
          <div style="color:#1a1a1a; font-size:clamp(1.9rem, 7vw, 2.4rem); font-weight:700; line-height:1.2;">
            {pct:.2f}%
          </div>
          <div style="color:#1a1a1a; font-size:0.98rem; margin-top:6px;">{msg}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def set_all_no(cols):
    for c in cols:
        if c in YES_NO:
            st.session_state[c] = "No"


def set_labs_normal(cols):
    for c in cols:
        if c not in STATUS_COLS:
            continue
        if c in cat_options:
            for o in cat_options[c]:
                if status_name(o) == "Normal":
                    st.session_state[c] = o
                    break
        else:
            st.session_state[c] = "Normal"


def reset_section(cols):
    for c in cols:
        st.session_state[c] = default_for(c)


def clear_all():
    for c in raw_cols:
        st.session_state[c] = default_for(c)


def sb_card(label_text, value_text):
    return (f'<div class="sb-card"><div class="sb-label">{label_text}</div>'
            f'<div class="sb-value">{value_text}</div></div>')


st.markdown(
    """
    <div class="app-header">
      <h1>📊 Pediatric Perioperative Risk Assessment</h1>
      <p>30-day mortality risk estimate</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "This calculator was developed for use at Hong Kong Children's Hospital (HKCH). "
    "It is not intended for transfer to other hospitals or patient populations."
)

with st.sidebar:
    st.markdown(
        '<div class="sb-header">'
        '<div class="sb-icon">🏥</div>'
        '<div><div class="sb-brand">Model information</div>'
        '<div class="sb-sub" style="margin-bottom:0;">HKCH risk calculator</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    cards = sb_card("Version", bundle.get("model_version", "unknown"))
    for k, v in bundle.get("training_metrics", {}).items():
        try:
            cards += sb_card(k, f"{float(v):.3f}")
        except (TypeError, ValueError):
            cards += sb_card(k, str(v))
    cards += sb_card("Low threshold", f"{low_t * 100:.2f}%")
    cards += sb_card("High threshold", f"{high_t * 100:.2f}%")
    st.markdown(cards, unsafe_allow_html=True)
    st.markdown('<div class="sb-credit">Developed and created by<br>'
                'V Yuen and J Tong, 2026</div>', unsafe_allow_html=True)

values = {}
placed = set()
for idx, (title, cols) in enumerate(SECTIONS):
    cols = [c for c in cols if c in raw_cols]
    if not cols:
        continue
    with st.container(border=True):
        st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
        shortcut = title in ("Pre-operative laboratory results",
                             "Medical history and risk factors")
        if shortcut:
            b1, b2, _ = st.columns([1.6, 1.1, 4.5])
        else:
            b2, _ = st.columns([1.1, 6.1])
        if title == "Pre-operative laboratory results":
            b1.button("Set all to Normal", key="labs_normal_btn", use_container_width=True,
                      on_click=set_labs_normal, args=(cols,),
                      help="Sets Hb, platelets, APTT, INR, pH and base excess to Normal.")
        elif title == "Medical history and risk factors":
            b1.button("Set all to No", key="all_no_btn", use_container_width=True,
                      on_click=set_all_no, args=(cols,),
                      help="Sets every field in this section to No.")
        b2.button("↺ Reset", key=f"reset_{idx}", use_container_width=True,
                  on_click=reset_section, args=(cols,),
                  help="Returns every field in this section to its starting value.")
        grid = st.columns(3)
        for i, c in enumerate(cols):
            with grid[i % 3]:
                values[c] = render_input(c)
            placed.add(c)

leftover = [c for c in raw_cols if c not in placed]
if leftover:
    with st.container(border=True):
        st.markdown('<div class="section-title">Other inputs</div>', unsafe_allow_html=True)
        grid = st.columns(3)
        for i, c in enumerate(leftover):
            with grid[i % 3]:
                values[c] = render_input(c)

st.write("")
col_calc, col_clear, _ = st.columns([1, 1, 4])
calc_clicked = col_calc.button("Calculate risk", type="primary")
col_clear.button("Clear all", key="clear_all_btn", on_click=clear_all,
                 help="Resets every field and removes the current result.")

if calc_clicked:
    missing = [label(c) for c in REQUIRED if c in values and pd.isna(values[c])]
    if missing:
        st.error("Please enter: " + ", ".join(missing))
        st.stop()

    X = pd.DataFrame([values])[raw_cols]
    prob = float(model.predict_proba(X)[0, 1])

    with st.container(border=True):
        st.markdown('<div class="section-title">Predicted 30-day mortality risk</div>',
                    unsafe_allow_html=True)
        risk_banner(prob)

        n_blank = int(X.isna().sum(axis=1).iloc[0])
        if n_blank >= 3:
            st.warning(f"{n_blank} inputs were left blank and filled in automatically. "
                       "Interpret this estimate with caution.")

    try:
        raw_names = list(pre.get_feature_names_out())
        Xt = pre.transform(X)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        xgb_model = model.named_steps["ensemble"].estimators_[1]
        sv = shap.TreeExplainer(xgb_model)(Xt.reshape(1, -1))
        with st.container(border=True):
            st.markdown('<div class="section-title">Main factors influencing this estimate</div>',
                        unsafe_allow_html=True)
            fig = shap_chart(raw_names, sv.values[0], X.iloc[0])
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Based on the XGBoost component of the ensemble. Bars show each factor's "
                       "push on the model's log-odds. They are not percentages and do not "
                       "prove cause.")
    except Exception as e:
        st.info(f"Explanation unavailable: {e}")

st.markdown(
    '<div class="disclaimer">Decision-support prototype developed for use at HKCH only. '
    'Not validated for other hospitals or patient populations. '
    'Not a substitute for clinical judgement.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div id="page-bottom"></div>'
    '<div class="jump-btns">'
    '<a href="#page-top" target="_self" title="Go to top">⬆</a>'
    '<a href="#page-bottom" target="_self" title="Go to bottom">⬇</a>'
    '</div>',
    unsafe_allow_html=True,
)

components.html(
    """
    <script>
      const p = window.parent;
      const doc = p.document;
      const scroller = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('section.main');
      let timer = null;
      function show() {
        const b = doc.querySelector('.jump-btns');
        if (!b) return;
        b.classList.add('active');
        clearTimeout(timer);
        timer = setTimeout(() => b.classList.remove('active'), 1500);
      }
      if (p.__jumpHandler && p.__jumpTarget) {
        ['scroll','touchstart','touchmove'].forEach(e =>
          p.__jumpTarget.removeEventListener(e, p.__jumpHandler));
      }
      p.__jumpHandler = show;
      p.__jumpTarget = scroller || p;
      ['scroll','touchstart','touchmove'].forEach(e =>
        p.__jumpTarget.addEventListener(e, show, {passive: true}));
    </script>
    """,
    height=0,
)
