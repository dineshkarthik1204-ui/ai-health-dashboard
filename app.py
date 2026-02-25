from pathlib import Path
import re

import altair as alt
import pandas as pd
import streamlit as st

from bot import run_ai_assistant_content_api
from language import SUPPORTED_LANGUAGES, translate_text
from model import train_or_load_local_model

st.set_page_config(page_title="Disease Prediction System", layout="wide")


def tr(text: str) -> str:
    return translate_text(text, st.session_state.get("app_language", "English"))


if "app_language" not in st.session_state:
    st.session_state["app_language"] = None

if st.session_state["app_language"] is None:
    st.markdown(f"## {translate_text('Select Language', 'English')}")
    selected_language = st.selectbox(translate_text("Choose your preferred language", "English"), SUPPORTED_LANGUAGES)
    if st.button(translate_text("Continue", "English"), type="primary"):
        st.session_state["app_language"] = selected_language
        st.rerun()
    st.stop()

active_lang = st.sidebar.selectbox(
    translate_text("Select Language", "English"),
    SUPPORTED_LANGUAGES,
    index=SUPPORTED_LANGUAGES.index(st.session_state["app_language"]),
)
if active_lang != st.session_state["app_language"]:
    st.session_state["app_language"] = active_lang
    st.rerun()

MONTH_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

DEFAULT_MEDICAL_PLACEHOLDER = "https://img.icons8.com/fluency/240/stethoscope.png"
DEFAULT_EXERCISE_GIF = "https://media.giphy.com/media/3o7TKsQ8UQ8mVw7uXm/giphy.gif"

MEDICINE_ICON_MAP = {
    "paracetamol": "https://img.icons8.com/fluency/240/pill.png",
    "amoxicillin": "https://img.icons8.com/fluency/240/antibiotic.png",
    "azithromycin": "https://img.icons8.com/fluency/240/medicine-bottle.png",
    "doxycycline": "https://img.icons8.com/fluency/240/capsule.png",
    "metformin": "https://img.icons8.com/fluency/240/insulin-pen.png",
    "amlodipine": "https://img.icons8.com/fluency/240/heart-with-pulse.png",
    "tb": "https://img.icons8.com/fluency/240/hospital-room.png",
    "dots": "https://img.icons8.com/fluency/240/hospital.png",
}

DIET_IMAGE_MAP = {
    "soup": "https://img.icons8.com/fluency/240/soup-plate.png",
    "fruits": "https://img.icons8.com/fluency/240/fruit-bag.png",
    "banana": "https://img.icons8.com/fluency/240/banana.png",
    "papaya": "https://img.icons8.com/fluency/240/papaya.png",
    "greens": "https://img.icons8.com/fluency/240/lettuce.png",
    "milk": "https://img.icons8.com/fluency/240/milk-bottle.png",
    "eggs": "https://img.icons8.com/fluency/240/eggs.png",
    "rice": "https://img.icons8.com/fluency/240/rice-bowl.png",
    "khichdi": "https://img.icons8.com/fluency/240/rice-bowl.png",
    "coconut water": "https://img.icons8.com/fluency/240/coconut-cocktail.png",
    "high protein": "https://img.icons8.com/fluency/240/chicken-leg.png",
}

EXERCISE_GIF_MAP = {
    "walk": "https://media.giphy.com/media/l0MYt5jPR6QX5pnqM/giphy.gif",
    "yoga": "https://media.giphy.com/media/3o6Zt481isNVuQI1l6/giphy.gif",
    "breathing": "https://media.giphy.com/media/26BRv0ThflsHCqDrG/giphy.gif",
    "rest": "https://media.giphy.com/media/l0MYGb1LuZ3n7dRnO/giphy.gif",
    "bed rest": "https://media.giphy.com/media/l0MYGb1LuZ3n7dRnO/giphy.gif",
    "exercise": "https://media.giphy.com/media/3o7TKsQ8UQ8mVw7uXm/giphy.gif",
}

WARNING_ICON_MAP = {
    "no smoking": "https://img.icons8.com/fluency/240/no-smoking.png",
    "no sweets": "https://img.icons8.com/fluency/240/no-sugar.png",
    "no street food": "https://img.icons8.com/fluency/240/no-fast-food.png",
    "no antibiotics": "https://img.icons8.com/fluency/240/no-drugs.png",
    "no tea": "https://img.icons8.com/fluency/240/no-tea.png",
    "avoid heavy work": "https://img.icons8.com/fluency/240/warning-shield.png",
    "never": "https://img.icons8.com/fluency/240/error.png",
    "avoid": "https://img.icons8.com/fluency/240/error.png",
}

SYMPTOM_MEDIA_MAP = {
    "fever": "https://img.icons8.com/fluency/240/thermometer.png",
    "high fever": "https://img.icons8.com/fluency/240/high-temperature.png",
    "cough": "https://img.icons8.com/fluency/240/coughing.png",
    "sore throat": "https://img.icons8.com/fluency/240/throat.png",
    "cold": "https://img.icons8.com/fluency/240/nasal.png",
    "headache": "https://img.icons8.com/fluency/240/headache.png",
    "body pain": "https://img.icons8.com/fluency/240/bones.png",
    "joint pain": "https://img.icons8.com/fluency/240/knee-joint.png",
    "stomach pain": "https://img.icons8.com/fluency/240/stomach.png",
    "vomiting": "https://img.icons8.com/fluency/240/vomited.png",
    "nausea": "https://img.icons8.com/fluency/240/nausea.png",
    "diarrhea": "https://img.icons8.com/fluency/240/toilet.png",
    "fatigue": "https://img.icons8.com/fluency/240/tired.png",
    "weakness": "https://img.icons8.com/fluency/240/low-battery.png",
    "chills": "https://img.icons8.com/fluency/240/winter.png",
    "rash": "https://img.icons8.com/fluency/240/rash.png",
    "breath": "https://img.icons8.com/fluency/240/lungs.png",
    "chest pain": "https://img.icons8.com/fluency/240/heart-with-pulse.png",
    "dizziness": "https://img.icons8.com/fluency/240/dizzy-person.png",
    "pain": "https://img.icons8.com/fluency/240/physical-pain.png",
}

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(140deg, #f7fbff 0%, #ecf6ff 100%);
        color: #17324d;
    }
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #0e4f7e;
        margin-bottom: 0.25rem;
    }
    .sub-title {
        color: #3a6787;
        margin-bottom: 1.25rem;
    }
    .panel {
        background: #ffffff;
        border: 1px solid #dbeaf8;
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 8px 18px rgba(18, 74, 114, 0.08);
        margin-bottom: 1rem;
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
    }
    .panel:hover {
        transform: translateY(-4px);
        border-color: #8fc2e6;
        box-shadow: 0 14px 30px rgba(18, 74, 114, 0.18);
    }
    .seasonal-card {
        background: linear-gradient(120deg, #e8f5e9 0%, #d7f0db 50%, #c8e6c9 100%);
        border: 1px solid #9ccc65;
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 8px 20px rgba(27, 94, 32, 0.15);
        margin-bottom: 1rem;
        animation: seasonalPulse 2.4s ease-in-out infinite;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .seasonal-card:hover {
        transform: translateY(-5px) scale(1.01);
        box-shadow: 0 14px 30px rgba(27, 94, 32, 0.28);
    }
    @keyframes seasonalPulse {
        0% { box-shadow: 0 8px 20px rgba(27, 94, 32, 0.12); }
        50% { box-shadow: 0 12px 28px rgba(27, 94, 32, 0.22); }
        100% { box-shadow: 0 8px 20px rgba(27, 94, 32, 0.12); }
    }
    .prediction {
        font-size: 2rem;
        font-weight: 800;
        color: #0b436a;
        margin: 0.3rem 0 0.4rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.4rem 0.85rem;
        border-radius: 999px;
        color: #fff;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .risk-high { background: #d83933; }
    .risk-medium { background: #fdd835; color: #1f2937; }
    .risk-low { background: #2a9d55; }
    .stButton > button[kind="primary"] {
        background-color: #43a047 !important;
        border-color: #43a047 !important;
        color: #ffffff !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #2e7d32 !important;
        border-color: #2e7d32 !important;
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(46, 125, 50, 0.35);
    }
    .stButton > button[kind="primary"]:active {
        background-color: #1b5e20 !important;
        border-color: #1b5e20 !important;
        transform: translateY(0);
    }
    .stMultiSelect [data-baseweb="tag"] {
        background-color: #43a047 !important;
        border-color: #43a047 !important;
        color: #ffffff !important;
    }
    .stMultiSelect [data-baseweb="tag"]:hover {
        background-color: #2e7d32 !important;
        border-color: #2e7d32 !important;
    }
    .stMultiSelect [data-baseweb="tag"]:active {
        background-color: #1b5e20 !important;
        border-color: #1b5e20 !important;
    }
    .stTextInput > div > div:hover,
    .stTextArea > div > div > textarea:hover,
    .stSelectbox > div > div:hover,
    .stNumberInput > div > div:hover,
    .stDateInput > div > div:hover,
    .stMultiSelect [data-baseweb="select"]:hover,
    .stSlider:hover,
    [data-testid="stMetric"]:hover,
    [data-testid="stDataFrame"]:hover,
    [data-testid="stVegaLiteChart"]:hover,
    [data-testid="stExpander"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(17, 102, 154, 0.16);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .stTextInput input,
    .stSelectbox input,
    .stMultiSelect input {
        transition: all 0.2s ease;
    }
    .stTextInput input:focus,
    .stSelectbox input:focus,
    .stMultiSelect input:focus {
        font-weight: 700 !important;
        letter-spacing: 0.2px;
        border-color: #43a047 !important;
        box-shadow: 0 0 0 2px rgba(67, 160, 71, 0.25) !important;
    }
    .advice-card {
        border-radius: 14px;
        border: 1px solid #d4e6f5;
        padding: 12px 14px;
        min-height: 110px;
        margin-bottom: 8px;
        background: #ffffff;
    }
    .advice-blue {
        border-left: 8px solid #1976d2;
        background: linear-gradient(180deg, #f2f8ff 0%, #ffffff 100%);
    }
    .advice-green {
        border-left: 8px solid #2e7d32;
        background: linear-gradient(180deg, #eff9f1 0%, #ffffff 100%);
    }
    .advice-red {
        border-left: 8px solid #c62828;
        background: linear-gradient(180deg, #fff2f2 0%, #ffffff 100%);
    }
    .advice-title {
        font-weight: 800;
        margin-bottom: 4px;
        color: #133857;
    }
    .advice-text {
        color: #1c2f40;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_dataset_paths() -> list[str]:
    candidates = [Path("data.xlsx"), Path("dataset.xlsx"), Path("dataset1.xlsx"), Path("dataset2.xlsx")]
    existing = [str(path) for path in candidates if path.exists()]
    if not existing:
        raise FileNotFoundError("No dataset file found. Add one of: data.xlsx, dataset.xlsx, dataset1.xlsx")
    return existing


def risk_from_confidence(score: float) -> str:
    if score >= 75:
        return "High"
    if score >= 45:
        return "Medium"
    return "Low"


def badge_class(risk: str) -> str:
    return {
        "High": "risk-high",
        "Medium": "risk-medium",
        "Low": "risk-low",
    }.get(risk, "risk-medium")


def confidence_chart(score: float, risk: str) -> None:
    bounded_score = max(min(score, 100.0), 0.0)
    risk_palette = {
        "Low": ("#2a9d55", "#d9f2e3"),
        "Medium": ("#fdd835", "#fff6c4"),
        "High": ("#d83933", "#f8d9d8"),
    }
    primary_color, secondary_color = risk_palette.get(risk, ("#2a9d55", "#d9f2e3"))
    chart_df = pd.DataFrame(
        {
            "Segment": [tr("Confidence"), tr("Remaining")],
            "Value": [bounded_score, 100.0 - bounded_score],
        }
    )
    hover_segment = alt.selection_point(fields=["Segment"], on="mouseover", empty=True)
    donut_chart = (
        alt.Chart(chart_df)
        .mark_arc(innerRadius=85, cornerRadius=8)
        .encode(
            theta=alt.Theta("Value:Q"),
            color=alt.Color(
                "Segment:N",
                scale=alt.Scale(
                    domain=[tr("Confidence"), tr("Remaining")],
                    range=[primary_color, secondary_color],
                ),
                legend=alt.Legend(title=tr("Prediction")),
            ),
            opacity=alt.condition(hover_segment, alt.value(1.0), alt.value(0.85)),
            tooltip=[
                alt.Tooltip("Segment:N", title=tr("Part")),
                alt.Tooltip("Value:Q", title=tr("Percent"), format=".2f"),
            ],
        )
        .add_params(hover_segment)
        .properties(height=300)
        .interactive()
    )
    center_text = (
        alt.Chart(pd.DataFrame({"label": [f"{bounded_score:.2f}%"]}))
        .mark_text(fontSize=28, fontWeight="bold", color="#1b5e20")
        .encode(text="label:N")
    )
    st.altair_chart(donut_chart + center_text, use_container_width=True)


@st.cache_data
def load_dashboard_df(data_paths: list[str]) -> pd.DataFrame:
    frames = [pd.read_excel(path, engine="openpyxl") for path in data_paths]
    return pd.concat(frames, ignore_index=True)


def normalize_month(value) -> int | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.isdigit():
        num = int(text)
        return num if 1 <= num <= 12 else None
    month_name_to_num = {name.lower(): idx for idx, name in enumerate(MONTH_ORDER, start=1)}
    month_short_to_num = {name[:3].lower(): idx for idx, name in enumerate(MONTH_ORDER, start=1)}
    text_lower = text.lower()
    if text_lower in month_name_to_num:
        return month_name_to_num[text_lower]
    if text_lower[:3] in month_short_to_num:
        return month_short_to_num[text_lower[:3]]
    return None


def prepare_dashboard_data(df: pd.DataFrame) -> pd.DataFrame:
    work_df = df.copy()
    work_df["Disease"] = work_df["Disease"].astype(str).str.strip()
    work_df = work_df[work_df["Disease"] != ""]
    if "Gender" in work_df.columns:
        work_df["Gender"] = work_df["Gender"].astype(str).str.strip().replace({"": "Unknown"})
    if "Year" in work_df.columns:
        work_df["Year"] = pd.to_numeric(work_df["Year"], errors="coerce").astype("Int64")
    if "Month" in work_df.columns:
        work_df["MonthNum"] = work_df["Month"].apply(normalize_month)
        work_df["MonthName"] = work_df["MonthNum"].apply(
            lambda n: MONTH_ORDER[int(n) - 1] if pd.notna(n) and 1 <= int(n) <= 12 else None
        )
    else:
        work_df["MonthNum"] = pd.NA
        work_df["MonthName"] = pd.NA
    return work_df


def _canonical_text(value: str) -> str:
    text = str(value).strip().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def split_symptoms(raw_text: str) -> list[str]:
    if not raw_text:
        return []
    text = str(raw_text).strip()
    text_lower = text.lower()

    # If user writes a free sentence ("I am suffering stomach pain"),
    # extract known symptom keywords directly for cleaner UI.
    has_delimiter = bool(re.search(r"[,/;|]", text_lower))
    if not has_delimiter:
        matched = []
        for key in sorted(SYMPTOM_MEDIA_MAP.keys(), key=len, reverse=True):
            if key in text_lower:
                matched.append(key)
        if matched:
            deduped = []
            seen = set()
            for item in matched:
                if item not in seen:
                    deduped.append(item)
                    seen.add(item)
            return deduped

    normalized = re.sub(r"\s+(and|with)\s+", ", ", text, flags=re.IGNORECASE)
    tokens = re.split(r"[,/;|]+", normalized)
    out: list[str] = []
    filler_phrases = {"i am", "im", "i'm", "suffering", "suffer", "having", "feel", "feeling"}
    for token in tokens:
        t = token.strip()
        t_low = t.lower()
        if not t or t_low == "nan":
            continue
        if t_low.isdigit():
            continue
        if t_low in filler_phrases:
            continue
        out.append(t)
    return out


@st.cache_data
def extract_available_symptoms(df: pd.DataFrame) -> list[str]:
    if "Symptoms" not in df.columns:
        return []
    all_symptoms: list[str] = []
    for raw in df["Symptoms"].dropna().astype(str):
        all_symptoms.extend(split_symptoms(raw))
    unique = sorted(set(all_symptoms), key=lambda s: s.lower())
    return unique


@st.cache_data
def load_medicine_advice_df(path: str = "datasetmedi_sugg") -> pd.DataFrame:
    advice_path = Path(path)
    if not advice_path.exists() and not advice_path.suffix:
        for ext in [".xlsx", ".xls", ".csv"]:
            candidate = Path(f"{advice_path}{ext}")
            if candidate.exists():
                advice_path = candidate
                break
    if not advice_path.exists():
        return pd.DataFrame()

    if advice_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(advice_path, engine="openpyxl")
    elif advice_path.suffix.lower() == ".csv":
        df = pd.read_csv(advice_path)
    else:
        return pd.DataFrame()
    required = [
        "disease",
        "medicine_used",
        "diet_followed",
        "exercise_recommended",
        "what_to_do",
        "what_not_to_do",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return pd.DataFrame()

    work = df[required].copy()
    for col in required:
        work[col] = work[col].astype(str).str.strip()
    work = work[(work["disease"] != "") & (work["disease"].str.lower() != "nan")]
    return work


def get_advice_for_disease(advice_df: pd.DataFrame, disease_name: str) -> dict[str, str] | None:
    if advice_df.empty or not disease_name:
        return None

    query = _canonical_text(disease_name)
    work = advice_df.copy()
    work["_canon"] = work["disease"].apply(_canonical_text)

    exact = work[work["_canon"] == query]
    if exact.empty:
        contains = work[work["_canon"].str.contains(query, na=False)]
        if contains.empty:
            contains = work[work["_canon"].apply(lambda x: x in query if x else False)]
        match = contains
    else:
        match = exact

    if match.empty:
        return None

    def most_common_or_first(series: pd.Series) -> str:
        cleaned = series.dropna().astype(str).str.strip()
        cleaned = cleaned[(cleaned != "") & (cleaned.str.lower() != "nan")]
        if cleaned.empty:
            return "Not available"
        modes = cleaned.mode()
        return str(modes.iloc[0] if not modes.empty else cleaned.iloc[0])

    return {
        "disease": most_common_or_first(match["disease"]),
        "medicine_used": most_common_or_first(match["medicine_used"]),
        "diet_followed": most_common_or_first(match["diet_followed"]),
        "exercise_recommended": most_common_or_first(match["exercise_recommended"]),
        "what_to_do": most_common_or_first(match["what_to_do"]),
        "what_not_to_do": most_common_or_first(match["what_not_to_do"]),
    }


def select_media_url(value: str, mapping: dict[str, str], default_url: str) -> str:
    text = _canonical_text(value)
    for key in sorted(mapping.keys(), key=len, reverse=True):
        if key in text:
            return mapping[key]
    return default_url


def combine_symptoms_text(selected: list[str], manual_text: str) -> str:
    merged = selected + split_symptoms(manual_text)
    deduped: list[str] = []
    seen: set[str] = set()
    for item in merged:
        key = _canonical_text(item)
        if key and key not in seen:
            seen.add(key)
            deduped.append(item.strip())
    return ", ".join(deduped)


def _prepare_seasonal_patient_frames(engineered_history: pd.DataFrame) -> pd.DataFrame:
    if engineered_history.empty:
        return pd.DataFrame()

    view = engineered_history.copy()
    view["Date"] = pd.to_datetime(view["Date"], errors="coerce")
    view = view.dropna(subset=["Date", "Disease", "State", "Cases"]).copy()
    view["Cases"] = pd.to_numeric(view["Cases"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if "Admissions" in view.columns:
        view["Admissions"] = pd.to_numeric(view["Admissions"], errors="coerce").fillna(view["Cases"]).clip(lower=0.0)
    else:
        view["Admissions"] = view["Cases"]

    view["Year"] = view["Date"].dt.year.astype(int)
    view["MonthNum"] = view["Date"].dt.month.astype(int)
    view["MonthName"] = view["Date"].dt.month_name()
    view["MonthStart"] = view["Date"].dt.to_period("M").dt.to_timestamp()

    monthly = (
        view.groupby(["MonthStart", "Year", "MonthNum", "MonthName", "Disease"], as_index=False)[["Cases", "Admissions"]]
        .sum()
        .sort_values("MonthStart")
    )
    return monthly


def render_seasonal_patient_analytics(artifacts) -> None:
    monthly_df = _prepare_seasonal_patient_frames(artifacts.engineered_history)
    if monthly_df.empty:
        st.info(tr("Not enough historical rows to render patient analytics."))
        return

    st.markdown(f"**{tr('Patient Burden Analytics (Monthly/Yearly)')}**")
    disease_options = sorted(monthly_df["Disease"].dropna().unique().tolist())
    selected_diseases = st.multiselect(
        tr("Choose diseases for analytics"),
        options=disease_options,
        default=disease_options[: min(6, len(disease_options))],
        key="seasonal_disease_select",
    )
    if selected_diseases:
        monthly_df = monthly_df[monthly_df["Disease"].isin(selected_diseases)]

    if monthly_df.empty:
        st.warning(tr("No data left after disease filter."))
        return

    m1, m2 = st.columns(2)
    m1.metric(tr("Total Patients Suffered"), f"{monthly_df['Cases'].sum():,.0f}")
    m2.metric(tr("Total Patients Admitted"), f"{monthly_df['Admissions'].sum():,.0f}")

    monthly_rollup = monthly_df.groupby("MonthStart", as_index=False)[["Cases", "Admissions"]].sum()
    monthly_long = monthly_rollup.melt(
        id_vars=["MonthStart"],
        value_vars=["Cases", "Admissions"],
        var_name="Metric",
        value_name="Patients",
    )
    monthly_long["MetricLabel"] = monthly_long["Metric"].map({"Cases": tr("Suffered"), "Admissions": tr("Admitted")})
    trend_chart = (
        alt.Chart(monthly_long)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X("MonthStart:T", title=tr("Month")),
            y=alt.Y("Patients:Q", title=tr("Patients")),
            color=alt.Color(
                "MetricLabel:N",
                scale=alt.Scale(domain=[tr("Suffered"), tr("Admitted")], range=["#1e88e5", "#e53935"]),
                title=tr("Type"),
            ),
            tooltip=[
                alt.Tooltip("MonthStart:T", title=tr("Month")),
                alt.Tooltip("MetricLabel:N", title=tr("Metric")),
                alt.Tooltip("Patients:Q", title=tr("Patients"), format=",.0f"),
            ],
        )
        .properties(height=330, title=tr("Monthly Trend: Suffered vs Admitted"))
        .interactive()
    )
    st.altair_chart(trend_chart, use_container_width=True)

    st.markdown(f"**{tr('Monthly Patients: Suffered vs Admitted')}**")
    pulse_df = monthly_df.groupby("MonthStart", as_index=False)[["Cases", "Admissions"]].sum().sort_values("MonthStart")
    pulse_df["MonthLabel"] = pulse_df["MonthStart"].dt.strftime("%Y-%m")
    month_options = pulse_df["MonthLabel"].tolist()
    selected_month = st.select_slider(
        tr("Month"),
        options=month_options,
        value=month_options[-1],
        key="seasonal_pulse_month",
    )

    pulse_long = pulse_df.melt(
        id_vars=["MonthStart", "MonthLabel"],
        value_vars=["Cases", "Admissions"],
        var_name="Metric",
        value_name="Patients",
    )
    pulse_long["MetricLabel"] = pulse_long["Metric"].map({"Cases": tr("Suffered"), "Admissions": tr("Admitted")})
    pulse_long["highlight"] = pulse_long["MonthLabel"] == selected_month

    pulse_area = (
        alt.Chart(pulse_long)
        .mark_area(opacity=0.28)
        .encode(
            x=alt.X("MonthStart:T", title=tr("Month")),
            y=alt.Y("Patients:Q", title=tr("Patients")),
            color=alt.Color(
                "MetricLabel:N",
                scale=alt.Scale(domain=[tr("Suffered"), tr("Admitted")], range=["#1976d2", "#ef6c00"]),
                title=tr("Type"),
            ),
            tooltip=[
                alt.Tooltip("MonthLabel:N", title=tr("Month")),
                alt.Tooltip("MetricLabel:N", title=tr("Type")),
                alt.Tooltip("Patients:Q", title=tr("Patients"), format=",.0f"),
            ],
        )
    )
    pulse_line = (
        alt.Chart(pulse_long)
        .mark_line(strokeWidth=3.5)
        .encode(
            x="MonthStart:T",
            y="Patients:Q",
            color=alt.Color("MetricLabel:N", scale=alt.Scale(domain=[tr("Suffered"), tr("Admitted")], range=["#1976d2", "#ef6c00"])),
        )
    )
    pulse_focus = (
        alt.Chart(pulse_long[pulse_long["highlight"]])
        .mark_circle(size=280, stroke="white", strokeWidth=2)
        .encode(
            x="MonthStart:T",
            y="Patients:Q",
            color=alt.Color("MetricLabel:N", scale=alt.Scale(domain=[tr("Suffered"), tr("Admitted")], range=["#1976d2", "#ef6c00"])),
            tooltip=[
                alt.Tooltip("MonthLabel:N", title=tr("Month")),
                alt.Tooltip("MetricLabel:N", title=tr("Type")),
                alt.Tooltip("Patients:Q", title=tr("Patients"), format=",.0f"),
            ],
        )
    )
    pulse_chart = (pulse_area + pulse_line + pulse_focus).properties(
        height=340,
        title=tr("Monthly Suffered vs Admitted Patients"),
    )
    st.altair_chart(pulse_chart.interactive(), use_container_width=True)


def render_symptom_media_gallery(symptoms: list[str]) -> None:
    if not symptoms:
        return
    st.markdown(f"**{tr('Symptom Visual Guide')}**")
    cols = st.columns(4, gap="medium")
    for idx, symptom in enumerate(symptoms):
        with cols[idx % 4]:
            media_url = select_media_url(symptom, SYMPTOM_MEDIA_MAP, DEFAULT_MEDICAL_PLACEHOLDER)
            st.markdown(
                f"""
                <div class="advice-card advice-blue">
                    <div class="advice-title">{symptom}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.image(media_url, use_container_width=True)


def render_advice_card(title: str, value: str, tone: str, image_url: str) -> None:
    css_class = {
        "blue": "advice-blue",
        "green": "advice-green",
        "red": "advice-red",
    }.get(tone, "advice-blue")

    st.markdown(
        f"""
        <div class="advice-card {css_class}">
            <div class="advice-title">{title}</div>
            <div class="advice-text">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.image(image_url, use_container_width=True)


def render_disease_advice_block(advice_df: pd.DataFrame, disease_name: str, probability_pct: float) -> None:
    advice = get_advice_for_disease(advice_df, disease_name)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.write(f"**{tr('Disease')}:** {disease_name}")
    st.write(f"**{tr('Model Confidence')}:** {probability_pct:.2f}%")

    if not advice:
        st.info(tr("No matching medicine/diet/exercise/do-don't guidance found for this disease."))
        st.markdown("</div>", unsafe_allow_html=True)
        return

    med_img = select_media_url(advice["medicine_used"], MEDICINE_ICON_MAP, DEFAULT_MEDICAL_PLACEHOLDER)
    diet_img = select_media_url(advice["diet_followed"], DIET_IMAGE_MAP, DEFAULT_MEDICAL_PLACEHOLDER)
    exercise_gif = select_media_url(advice["exercise_recommended"], EXERCISE_GIF_MAP, DEFAULT_EXERCISE_GIF)
    warning_img = select_media_url(advice["what_not_to_do"], WARNING_ICON_MAP, DEFAULT_MEDICAL_PLACEHOLDER)

    c1, c2, c3, c4 = st.columns(4, gap="large")
    with c1:
        render_advice_card(tr("Medicine"), advice["medicine_used"], "blue", med_img)
    with c2:
        render_advice_card(tr("Diet to Follow"), advice["diet_followed"], "green", diet_img)
    with c3:
        render_advice_card(tr("Exercise"), advice["exercise_recommended"], "green", exercise_gif)
    with c4:
        render_advice_card(tr("What Not To Do"), advice["what_not_to_do"], "red", warning_img)

    st.markdown(
        """
        <div class="advice-card advice-green">
            <div class="advice-title">{}</div>
            <div class="advice-text">{}</div>
        </div>
        """.format(tr("What To Do"), advice["what_to_do"]),
        unsafe_allow_html=True,
    )
    st.caption(tr("This is informational support and not a substitute for doctor consultation."))
    st.markdown("</div>", unsafe_allow_html=True)


def render_interactive_dashboard(df: pd.DataFrame) -> None:
    st.subheader(tr("Interactive Dashboard"))
    filtered_df = prepare_dashboard_data(df)
    
    def default_three(options: list[str]) -> list[str]:
        return options[: min(3, len(options))]

    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)
    with filter_col1:
        all_diseases = sorted(filtered_df["Disease"].dropna().unique().tolist())
        selected_diseases = st.multiselect(tr("Disease Filter"), all_diseases, default=default_three(all_diseases))
    with filter_col2:
        if "Gender" in filtered_df.columns:
            all_genders = sorted(filtered_df["Gender"].dropna().unique().tolist())
            selected_genders = st.multiselect(tr("Gender Filter"), all_genders, default=default_three(all_genders))
        else:
            selected_genders = []
    with filter_col3:
        if "Year" in filtered_df.columns and filtered_df["Year"].dropna().any():
            year_values = filtered_df["Year"].dropna().astype(int)
            min_year = int(year_values.min())
            max_year = int(year_values.max())
            selected_year_range = st.slider(tr("Year Range"), min_year, max_year, (min_year, max_year))
        else:
            selected_year_range = None
    with filter_col4:
        available_months = [m for m in MONTH_ORDER if m in set(filtered_df["MonthName"].dropna().tolist())]
        selected_months = st.multiselect(tr("Month Filter"), available_months, default=default_three(available_months))

    if selected_diseases:
        filtered_df = filtered_df[filtered_df["Disease"].isin(selected_diseases)]
    if "Gender" in filtered_df.columns and selected_genders:
        filtered_df = filtered_df[filtered_df["Gender"].isin(selected_genders)]
    if selected_year_range is not None:
        filtered_df = filtered_df[
            filtered_df["Year"].notna()
            & (filtered_df["Year"] >= selected_year_range[0])
            & (filtered_df["Year"] <= selected_year_range[1])
        ]
    if selected_months:
        filtered_df = filtered_df[filtered_df["MonthName"].isin(selected_months)]

    if filtered_df.empty:
        st.warning(tr("No rows match the selected filters."))
        return

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric(tr("Total Cases"), f"{len(filtered_df):,}")
    metric_col2.metric(tr("Diseases"), filtered_df["Disease"].nunique())
    if "Age" in filtered_df.columns:
        avg_age = pd.to_numeric(filtered_df["Age"], errors="coerce").dropna().mean()
        metric_col3.metric(tr("Average Age"), f"{avg_age:.1f}" if pd.notna(avg_age) else tr("N/A"))
    else:
        metric_col3.metric(tr("Average Age"), tr("N/A"))

    disease_counts = (
        filtered_df.groupby("Disease", as_index=False)
        .size()
        .rename(columns={"size": "Cases"})
        .sort_values("Cases", ascending=False)
    )

    min_cases = int(disease_counts["Cases"].min())
    max_cases = int(disease_counts["Cases"].max())
    case_range = st.slider(tr("Cases Range Filter"), min_cases, max_cases, (min_cases, max_cases))
    disease_counts = disease_counts[
        (disease_counts["Cases"] >= case_range[0]) & (disease_counts["Cases"] <= case_range[1])
    ].sort_values("Cases", ascending=False)
    if disease_counts.empty:
        st.warning(tr("No diseases match the selected cases range."))
        return

    filtered_df = filtered_df[filtered_df["Disease"].isin(disease_counts["Disease"])]

    def classify_severity(cases: int) -> str:
        if cases >= int(disease_counts["Cases"].quantile(0.67)):
            return "High"
        if cases >= int(disease_counts["Cases"].quantile(0.34)):
            return "Medium"
        return "Low"

    disease_counts["Severity"] = disease_counts["Cases"].apply(classify_severity)
    severity_domain = [tr("Low"), tr("Medium"), tr("High")]
    disease_counts["SeverityLabel"] = disease_counts["Severity"].apply(tr)
    monthly_counts = (
        filtered_df.dropna(subset=["MonthNum"])
        .groupby(["MonthNum", "MonthName"], as_index=False)
        .size()
        .rename(columns={"size": "Cases"})
        .sort_values("MonthNum")
    )

    pie_df = disease_counts.copy()
    total_cases = float(pie_df["Cases"].sum())
    pie_df["SharePct"] = (pie_df["Cases"] / total_cases * 100.0) if total_cases > 0 else 0.0

    chart_left, chart_right = st.columns([1.3, 1], gap="large")
    with chart_left:
        disease_select = alt.selection_point(fields=["Disease"], empty=True)
        hover_select = alt.selection_point(fields=["Disease"], on="mouseover", empty=True)

        vertical_bar_chart = (
            alt.Chart(disease_counts)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X(
                    "Disease:N",
                    sort="-y",
                    title=tr("Disease"),
                    axis=alt.Axis(labelAngle=-35, labelFontSize=12, titleFontSize=14),
                ),
                y=alt.Y(
                    "Cases:Q",
                    title=tr("Number of Patients"),
                    axis=alt.Axis(grid=False, labelFontSize=13, titleFontSize=14),
                ),
                color=alt.Color(
                    "SeverityLabel:N",
                    scale=alt.Scale(
                        domain=severity_domain,
                        range=["#43a047", "#ff9800", "#e53935"],
                    ),
                    legend=alt.Legend(title=tr("Case Level")),
                ),
                opacity=alt.condition(disease_select, alt.value(1.0), alt.value(0.7)),
                stroke=alt.condition(hover_select, alt.value("#0d47a1"), alt.value("#1d3b53")),
                strokeWidth=alt.condition(hover_select, alt.value(2), alt.value(0.7)),
                tooltip=[
                    alt.Tooltip("Disease:N", title=tr("Disease")),
                    alt.Tooltip("Cases:Q", title=tr("Patients")),
                    alt.Tooltip("SeverityLabel:N", title=tr("Severity")),
                ],
            )
            .add_params(disease_select)
            .add_params(hover_select)
            .properties(title=tr("Number of People Affected by Disease"), height=420)
            .interactive()
        )
        value_labels = (
            alt.Chart(disease_counts)
            .mark_text(dy=-8, fontSize=12, color="#143a56", fontWeight="bold")
            .encode(
                x=alt.X("Disease:N", sort="-y"),
                y=alt.Y("Cases:Q"),
                text=alt.Text("Cases:Q"),
            )
            .transform_filter(disease_select)
        )
        st.altair_chart(vertical_bar_chart + value_labels, use_container_width=True)

    with chart_right:
        pie_select = alt.selection_point(fields=["Disease"], empty=True)
        pie_hover = alt.selection_point(fields=["Disease"], on="mouseover", empty=True)
        pie_chart = (
            alt.Chart(pie_df)
            .mark_arc(innerRadius=88, cornerRadius=4, padAngle=0.01)
            .encode(
                theta=alt.Theta("Cases:Q", sort="-x"),
                color=alt.Color(
                    "Disease:N",
                    scale=alt.Scale(scheme="category20b"),
                    legend=alt.Legend(title=tr("Disease"), orient="bottom", columns=2),
                ),
                opacity=alt.condition(pie_select, alt.value(1.0), alt.value(0.72)),
                stroke=alt.condition(pie_hover, alt.value("#0d47a1"), alt.value("#ffffff")),
                strokeWidth=alt.condition(pie_hover, alt.value(1.8), alt.value(0.8)),
                tooltip=[
                    alt.Tooltip("Disease:N", title=tr("Disease")),
                    alt.Tooltip("Cases:Q", title=tr("Patients"), format=","),
                    alt.Tooltip("SharePct:Q", title=tr("Share (%)"), format=".2f"),
                ],
            )
            .transform_filter(disease_select)
            .add_params(disease_select)
            .add_params(pie_select)
            .add_params(pie_hover)
            .properties(title=tr("Disease Share"), height=420)
        )
        center_label = (
            alt.Chart(pd.DataFrame({"label": [tr("Disease Share")]}))
            .mark_text(fontSize=14, color="#2b4b66", fontWeight="bold")
            .encode(text="label:N")
        )
        st.altair_chart((pie_chart + center_label).interactive(), use_container_width=True)

    if not monthly_counts.empty:
        monthly_view = monthly_counts.copy()
        risk_rank = monthly_view["Cases"].rank(method="average", pct=True)
        monthly_view["RiskLevel"] = pd.cut(
            risk_rank,
            bins=[0.0, 0.33, 0.66, 1.0],
            labels=["Low", "Medium", "High"],
            include_lowest=True,
        )
        monthly_view["RiskLabel"] = monthly_view["RiskLevel"].astype(str).apply(tr)
        monthly_view["CasesLabel"] = monthly_view["Cases"].round(0).astype(int).astype(str)

        line_base = alt.Chart(monthly_view).encode(
            x=alt.X(
                "MonthName:N",
                sort=MONTH_ORDER,
                title=tr("Month"),
                axis=alt.Axis(labelFontSize=13, titleFontSize=15, labelAngle=0),
            ),
            y=alt.Y(
                "Cases:Q",
                title=tr("People Sick"),
                axis=alt.Axis(labelFontSize=13, titleFontSize=15),
            ),
            tooltip=[
                alt.Tooltip("MonthName:N", title=tr("Month")),
                alt.Tooltip("Cases:Q", title=tr("People Sick")),
                alt.Tooltip("RiskLabel:N", title=tr("Risk")),
            ],
        )
        line_layer = line_base.mark_line(strokeWidth=4, color="#1f5a99")
        point_layer = line_base.mark_circle(size=220, stroke="white", strokeWidth=1.8).encode(
            color=alt.Color(
                "RiskLabel:N",
                scale=alt.Scale(
                    domain=severity_domain,
                    range=["#2e7d32", "#f9a825", "#c62828"],
                ),
                legend=alt.Legend(title=tr("Risk Color")),
            )
        )
        value_labels = line_base.mark_text(dy=-14, fontSize=13, fontWeight="bold", color="#17324d").encode(
            text=alt.Text("CasesLabel:N")
        )
        line_chart = (line_layer + point_layer + value_labels).properties(
            title=tr("Monthly Health Trend (Green low, Red high)"),
            height=360,
        ).interactive()
        st.altair_chart(line_chart, use_container_width=True)
        st.caption(tr("Easy guide: Green means fewer people sick, Yellow means medium, Red means more people sick."))


def render_future_predict_disease_visualization(artifacts) -> None:
    forecast_df = artifacts.forecast_df.copy()
    if forecast_df.empty:
        st.info(tr("No future forecast data available."))
        return

    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"], errors="coerce")
    forecast_df = forecast_df.dropna(subset=["Date", "Disease", "Season", "PredictedCases"]).copy()
    if forecast_df.empty:
        st.info(tr("Future forecast rows are not valid for visualization."))
        return

    st.markdown(f"**{tr('Future Predict Disease')}**")
    st.caption(tr("Shows which disease is expected to occur most by future month and season."))

    disease_rank = (
        forecast_df.groupby("Disease", as_index=False)["PredictedCases"]
        .sum()
        .sort_values("PredictedCases", ascending=False)
    )
    disease_options = disease_rank.head(min(8, len(disease_rank)))["Disease"].tolist()
    selected = st.multiselect(
        tr("Future disease filter"),
        options=disease_options,
        default=disease_options[: min(5, len(disease_options))],
        key="future_disease_filter",
    )
    selected = selected or disease_options[: min(5, len(disease_options))]

    time_df = (
        forecast_df[forecast_df["Disease"].isin(selected)]
        .groupby(["Date", "Disease"], as_index=False)["PredictedCases"]
        .sum()
        .sort_values("Date")
    )
    if time_df.empty:
        st.warning(tr("No rows after future disease filter."))
        return

    line_chart = (
        alt.Chart(time_df)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X("Date:T", title=tr("Future Month")),
            y=alt.Y("PredictedCases:Q", title=tr("Predicted Patients")),
            color=alt.Color("Disease:N", scale=alt.Scale(scheme="tableau20"), title=tr("Disease")),
            tooltip=[
                alt.Tooltip("Date:T", title=tr("Month")),
                alt.Tooltip("Disease:N", title=tr("Disease")),
                alt.Tooltip("PredictedCases:Q", title=tr("Predicted Patients"), format=",.0f"),
            ],
        )
        .properties(height=320, title=tr("Future Disease Trend by Time"))
        .interactive()
    )
    st.altair_chart(line_chart, use_container_width=True)

    season_order = ["Winter", "Summer", "Rainy", "Post-Monsoon"]
    season_df = (
        forecast_df[forecast_df["Disease"].isin(selected)]
        .groupby(["Disease", "Season"], as_index=False)["PredictedCases"]
        .sum()
    )
    season_df["Season"] = pd.Categorical(season_df["Season"], categories=season_order, ordered=True)
    season_df = season_df.sort_values(["Season", "PredictedCases"], ascending=[True, False])
    season_top = season_df.groupby("Season", as_index=False).first()
    season_top["SeasonLabel"] = season_top["Season"].astype(str).apply(tr)
    season_top["CasesLabel"] = season_top["PredictedCases"].round(0).astype(int).astype(str)
    season_order_labels = [tr(s) for s in season_order]

    simple_bar = (
        alt.Chart(season_top)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("SeasonLabel:N", sort=season_order_labels, title=tr("Season")),
            y=alt.Y("PredictedCases:Q", title=tr("Predicted Patients")),
            color=alt.Color(
                "SeasonLabel:N",
                sort=season_order_labels,
                scale=alt.Scale(
                    domain=season_order_labels,
                    range=["#42a5f5", "#ffb74d", "#4db6ac", "#9575cd"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("SeasonLabel:N", title=tr("Season")),
                alt.Tooltip("Disease:N", title=tr("Most Expected Disease")),
                alt.Tooltip("PredictedCases:Q", title=tr("Predicted Patients"), format=",.0f"),
            ],
        )
        .properties(height=280, title=tr("Most Expected Disease in Each Season"))
    )
    labels = (
        alt.Chart(season_top)
        .mark_text(dy=-10, color="#17324d", fontSize=12, fontWeight="bold")
        .encode(x=alt.X("SeasonLabel:N", sort=season_order_labels), y=alt.Y("PredictedCases:Q"), text=alt.Text("CasesLabel:N"))
    )
    st.altair_chart((simple_bar + labels).interactive(), use_container_width=True)


def render_seasonal_outbreak_system() -> None:
    st.subheader(tr("Seasonal Outbreak Prediction System"))
    st.caption(tr("Forecasts surge diseases, high-risk states, and seasonal outbreak risk using dataset3season.xlsx."))

    controls_left, controls_mid, controls_right = st.columns([1, 1, 1.4], gap="large")
    with controls_left:
        forecast_horizon = st.slider(tr("Forecast Horizon (Months)"), 6, 12, 12, key="seasonal_horizon")
    with controls_mid:
        test_months = st.slider(tr("Test Window (Months)"), 3, 12, 6, key="seasonal_test_window")
    with controls_right:
        st.write("")
        run_now = st.button(tr("Run Seasonal Forecast"), type="primary", use_container_width=True, key="run_seasonal_btn")

    if run_now:
        try:
            with st.spinner(tr("Training seasonal outbreak models and generating forecasts...")):
                try:
                    from speed import run_fast_prediction_pipeline as run_prediction_pipeline
                except Exception:
                    from predict import run_prediction_pipeline
                from visualization import (
                    plot_disease_probability_ranking,
                )

                artifacts = run_prediction_pipeline(
                    file_candidates=["dataset3season.xlsx"],
                    test_months=test_months,
                    forecast_horizon=forecast_horizon,
                    output_dir="seasonal_outbreak_outputs",
                )
                st.session_state["seasonal_artifacts"] = artifacts
                st.session_state["seasonal_plotters"] = {
                    "disease_prob": plot_disease_probability_ranking,
                }
        except Exception as exc:  # noqa: BLE001
            st.error(f"{tr('Seasonal system failed')}: {exc}")

    artifacts = st.session_state.get("seasonal_artifacts")
    plotters = st.session_state.get("seasonal_plotters")
    if not artifacts or not plotters:
        st.info(tr("Click 'Run Seasonal Forecast' to generate predictions and visual insights."))
        return

    k1, k2, k3 = st.columns(3)
    k1.metric(tr("Best Model"), artifacts.best_model_name)
    k2.metric(tr("Highest Risk Season"), artifacts.highest_risk_season)
    k3.metric(tr("Forecast Rows"), f"{len(artifacts.forecast_df):,}")

    st.markdown(f"**{tr('Top 3 Diseases Likely to Surge')}**")
    st.dataframe(artifacts.top3_diseases, use_container_width=True)
    st.markdown(f"**{tr('Top 3 High-Risk States')}**")
    st.dataframe(artifacts.top3_states, use_container_width=True)
    render_future_predict_disease_visualization(artifacts)
    render_seasonal_patient_analytics(artifacts)

    v1, _ = plotters["disease_prob"](artifacts.disease_probability, top_n=10)
    st.pyplot(v1)
    st.caption(tr("Excellent look: simple and clear disease probability view."))


@st.cache_resource
def get_local_model_bundle(data_path: list[str]):
    # Cache prevents retraining on every UI interaction.
    return train_or_load_local_model(data_path=data_path, model_path="disease_model.pkl")


st.markdown(f'<div class="main-title">{tr("Disease Prediction System")}</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="sub-title">{tr("Local ML prediction in a clean medical dashboard.")}</div>',
    unsafe_allow_html=True,
)

try:
    dataset_paths = resolve_dataset_paths()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

dashboard_df = load_dashboard_df(dataset_paths)
local_accuracy = None
try:
    model_bundle = get_local_model_bundle(dataset_paths)
    local_accuracy = round(float(model_bundle["accuracy"]) * 100, 2)
except Exception as exc:  # noqa: BLE001
    st.error(f"{tr('Local model setup failed')}: {exc}")
    st.stop()

medicine_advice_df = load_medicine_advice_df("datasetmedi_sugg")

menu_sections = [
    "🏠 Dashboard Overview",
    "🔮 Future Forecast",
    "🧠 Patient Burden Analytics",
]

st.markdown("### Navigation")
active_section = st.radio(
    "Navigation",
    menu_sections,
    key="section_nav",
    horizontal=True,
    label_visibility="collapsed",
)


def render_seasonal_runner() -> bool:
    st.caption(tr("Forecasts surge diseases, high-risk states, and seasonal outbreak risk using dataset3season.xlsx."))
    controls_left, controls_mid, controls_right = st.columns([1, 1, 1.4], gap="large")
    with controls_left:
        forecast_horizon = st.slider(tr("Forecast Horizon (Months)"), 6, 12, 12, key="seasonal_horizon")
    with controls_mid:
        test_months = st.slider(tr("Test Window (Months)"), 3, 12, 6, key="seasonal_test_window")
    with controls_right:
        st.write("")
        run_now = st.button(tr("Run Seasonal Forecast"), type="primary", use_container_width=True, key="run_seasonal_btn")

    if run_now:
        try:
            with st.spinner(tr("Training seasonal outbreak models and generating forecasts...")):
                try:
                    from speed import run_fast_prediction_pipeline as run_prediction_pipeline
                except Exception:
                    from predict import run_prediction_pipeline
                from visualization import (
                    plot_disease_probability_ranking,
                )

                artifacts = run_prediction_pipeline(
                    file_candidates=["dataset3season.xlsx"],
                    test_months=test_months,
                    forecast_horizon=forecast_horizon,
                    output_dir="seasonal_outbreak_outputs",
                )
                st.session_state["seasonal_artifacts"] = artifacts
                st.session_state["seasonal_plotters"] = {
                    "disease_prob": plot_disease_probability_ranking,
                }
        except Exception as exc:  # noqa: BLE001
            st.error(f"{tr('Seasonal system failed')}: {exc}")

    artifacts = st.session_state.get("seasonal_artifacts")
    plotters = st.session_state.get("seasonal_plotters")
    if not artifacts or not plotters:
        st.info(tr("Click 'Run Seasonal Forecast' to generate predictions and visual insights."))
        return False
    return True


if active_section == "🏠 Dashboard Overview":
    top_left, top_mid, top_right = st.columns(3, gap="large")
    with top_left:
        st.markdown(
            """
            <div class="panel">
                <b>{}</b><br/>
                {}
            </div>
            """.format(tr("Interactive Charts"), tr("Filter and explore trends with live dashboards.")),
            unsafe_allow_html=True,
        )
    with top_mid:
        st.markdown(
            f"""
            <div class="panel">
                <b>{tr("Excel Data Source")}</b><br/>
                {", ".join(Path(p).name for p in dataset_paths)}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_right:
        st.markdown(
            """
            <div class="seasonal-card">
                <b>{}</b>
            </div>
            """.format(tr("Seasonal Outbreak Prediction System")),
            unsafe_allow_html=True,
        )
    st.markdown(
        f"""
        <div class="panel">
            <b>{tr("Local Model Accuracy (Test Split)")}</b>: {local_accuracy}%
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    render_interactive_dashboard(dashboard_df)
    st.markdown("</div>", unsafe_allow_html=True)

elif active_section == "🔮 Future Forecast":
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("🔮 " + tr("Future Forecast"))
    if render_seasonal_runner():
        artifacts = st.session_state["seasonal_artifacts"]
        render_future_predict_disease_visualization(artifacts)
    st.markdown("</div>", unsafe_allow_html=True)

elif active_section == "🧠 Patient Burden Analytics":
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("🧠 " + tr("Patient Burden Analytics (Monthly/Yearly)"))
    if render_seasonal_runner():
        artifacts = st.session_state["seasonal_artifacts"]
        render_seasonal_patient_analytics(artifacts)
    st.markdown("</div>", unsafe_allow_html=True)

elif active_section == "🤖 AI Assistant":
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("🤖 " + tr("AI Assistant"))
    with st.form("ai_assistant_form", clear_on_submit=False):
        symptom_text = st.text_input(
            tr("Ask AI"),
            placeholder=tr("Ask AI about your symptoms. Example: I have fever, cough, and body pain."),
        )
        ask_ai_submitted = st.form_submit_button(tr("Ask AI Assistant"), type="primary", use_container_width=True)

    combined_symptom_text = symptom_text.strip()

    if ask_ai_submitted:
        if not combined_symptom_text.strip():
            st.warning(tr("Please enter your question for AI assistant."))
            st.stop()

        try:
            result = run_ai_assistant_content_api(
                combined_symptom_text,
                language=st.session_state.get("app_language", "English"),
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"{tr('AI assistant failed')}: {exc}")
            st.stop()

        st.markdown(
            f"""
            <div class="panel">
                <b>{result.get('title', tr('AI Health Guidance'))}</b><br/>
                {result.get('overview', '')}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"{tr('Source')}: Google AI API")

        s1, s2 = st.columns([1.4, 1], gap="large")
        with s1:
            st.markdown(f"**{tr('What it may indicate')}**")
            for item in result.get("what_it_may_indicate", []):
                if str(item).strip():
                    st.write(f"- {item}")

            st.markdown(f"**{tr('What to do now')}**")
            for item in result.get("what_to_do_now", []):
                if str(item).strip():
                    st.write(f"- {item}")

            st.markdown(f"**{tr('Food and precautions')}**")
            for item in result.get("food_and_precautions", []):
                if str(item).strip():
                    st.write(f"- {item}")

            st.markdown(f"**{tr('When to seek doctor')}**")
            for item in result.get("when_to_seek_doctor", []):
                if str(item).strip():
                    st.write(f"- {item}")

        with s2:
            st.markdown(f"**{tr('Visual Guide')}**")
            images = result.get("images", [])
            if images:
                for img in images:
                    st.markdown(f"**{img.get('label', '')}**")
                    st.image(str(img.get("url", "")), use_container_width=True)
            else:
                st.info(tr("No related images available."))
    st.markdown("</div>", unsafe_allow_html=True)

elif active_section == "⚙ Model Info":
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("⚙ " + tr("Dataset Source"))
    st.write(f"{tr('Using datasets')}: `{', '.join(dataset_paths)}`")
    st.dataframe(dashboard_df.head())
    st.markdown(
        f"""
        <div class="panel">
            <b>{tr("Local Model Accuracy (Test Split)")}</b>: {local_accuracy}%
        </div>
        """,
        unsafe_allow_html=True,
    )
    artifacts = st.session_state.get("seasonal_artifacts")
    if artifacts is not None:
        k1, k2, k3 = st.columns(3)
        k1.metric(tr("Best Model"), artifacts.best_model_name)
        k2.metric(tr("Highest Risk Season"), artifacts.highest_risk_season)
        k3.metric(tr("Forecast Rows"), f"{len(artifacts.forecast_df):,}")
    st.markdown("</div>", unsafe_allow_html=True)
