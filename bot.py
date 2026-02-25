import streamlit as st
try:
    import google.generativeai as genai
except Exception:  # noqa: BLE001
    genai = None
from PIL import Image
import sqlite3
import datetime
try:
    from gtts import gTTS
except Exception:  # noqa: BLE001
    gTTS = None
import io
import os
import tempfile
import base64
import pandas as pd
try:
    import altair as alt
except Exception:  # noqa: BLE001
    alt = None

# --- CONFIGURATION & SETUP ---
if __name__ == "__main__":
    st.set_page_config(
        page_title="Arogyamytra",
        page_icon="icons8-medical-mobile-app-64.png",
        layout="wide",
        initial_sidebar_state="expanded"
    )

# Initialize Database for User History
def init_db():
    conn = sqlite3.connect('rural_health.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (phone TEXT PRIMARY KEY, history TEXT)''')
    conn.commit()
    conn.close()

init_db()


def _load_api_key_from_env_file(env_path: str = ".env") -> str:
    """Load GOOGLE_API_KEY/GEMINI_API_KEY from .env without extra dependencies."""
    if not os.path.exists(env_path):
        return ""
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw or raw.startswith("#") or "=" not in raw:
                    continue
                key, value = raw.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key in ("GOOGLE_API_KEY", "GEMINI_API_KEY") and value:
                    return value
    except Exception:
        return ""
    return ""

# --- BACKGROUND IMAGE ---
def set_bg_image():
    bg_path = "logo image.jpeg"
    if os.path.exists(bg_path):
        with open(bg_path, "rb") as f:
            bg_data = base64.b64encode(f.read()).decode()
        
        st.markdown(
            f"""
            <style>
            [data-testid="stAppViewContainer"]::before {{
                content: "";
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background-image: url("data:image/jpeg;base64,{bg_data}");
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                opacity: 0.5;
                z-index: -1;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )

if __name__ == "__main__":
    set_bg_image()

# --- CUSTOM CSS FOR ACCESSIBILITY ---
if __name__ == "__main__":
    st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&family=Roboto:wght@700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
        font-size: 22px;
    }
    
    .stApp {
        background-color: #f1f8e9;
    }
    
    h1 {
        color: #1b5e20;
        font-weight: 700;
        font-size: 4rem;
    }

    h2, h3 {
        color: #2e7d32;
        font-weight: 600;
        font-size: 2.5rem;
    }
    
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 4em;
        background: linear-gradient(135deg, #42a5f5 0%, #1565c0 100%);
        color: white;
        font-size: 24px;
        font-weight: 600;
        border: none;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    .report-card {
        background: white;
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        margin-bottom: 25px;
        border-left: 6px solid #2e7d32;
        font-size: 22px;
        line-height: 1.6;
    }
    
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {
        border-radius: 12px;
        border: 1px solid #c8e6c9;
        padding: 15px;
        background-color: #ffffff;
        font-size: 22px;
        transition: all 0.3s ease;
    }
    .stTextInput>div>div>input:focus, .stTextArea>div>div>textarea:focus {
        border-color: #1565c0;
        box-shadow: 0 0 10px rgba(21, 101, 192, 0.2);
    }
    [data-testid="stFileUploader"] section {
        background-color: #f0f8ff;
        border: 2px dashed #1565c0;
        border-radius: 15px;
    }
    .risk-high { border-left-color: #d32f2f; }
    
    /* Custom Tab Styling for Visibility and Attraction */
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
        background-color: transparent;
        padding-bottom: 15px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 75px;
        background-color: #ffffff;
        border-radius: 15px;
        color: #2e7d32;
        font-size: 28px;
        font-weight: 700;
        font-family: 'Roboto', sans-serif;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 2px solid #e8f5e9;
        flex-grow: 1;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #43a047 0%, #2e7d32 100%);
        color: white;
        border: none;
        box-shadow: 0 8px 15px rgba(46, 125, 50, 0.3);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# --- TRANSLATIONS ---
TRANSLATIONS = {
    'English': {
        'title': " Arogyamitra",
        'profile': "👤 Profile",
        'phone_lbl': "📱 Phone Number",
        'note': "Note: Turn on Location Services on your device.",
        'lang_sel': "Select Language / भाषा चुनें",
        'loc_lbl': "📍 Your Village/City",
        'loc_ph': "e.g., Rampur, Warangal",
        'tabs': ["🩺 Check Symptoms", "💊 Medicine Info", "📜 My History"],
        't1_h': "Tell us your problem",
        't1_c': "Speak, Type, or Upload a photo.",
        'in_mode': "Input Mode",
        'modes': ["🎤 Voice Record", "📝 Type Text", "📷 Upload Image"],
        'voice_lbl': "Record your symptoms",
        'text_lbl': "Describe symptoms here...",
        'img_lbl': "Upload photo (Wound/Skin/Eye)",
        'img_p': "Any pain or itching? (Optional)",
        'analyze': "Analyze Disease",
        'api_err': "API Key Required!",
        'loc_err': "Please enter location first.",
        'spin_doc': "Consulting AI Doctor...",
        't2_h': "Know your Medicine",
        'med_lbl': "Upload Medicine Photo",
        'scan': "Scan Medicine",
        'spin_med': "Scanning...",
        'hist_warn': "Login with phone number to see history.",
        'no_hist': "No history found.",
        'season': "🌦️ Seasonal Disease Alert",
    },
    'Hindi': {
        'title': " आरोग्यमित्र",
        'profile': "👤 प्रोफ़ाइल",
        'phone_lbl': "📱 फ़ोन नंबर",
        'note': "नोट: अपने डिवाइस पर लोकेशन चालू करें।",
        'lang_sel': "भाषा चुनें",
        'loc_lbl': "📍 आपका गाँव/शहर",
        'loc_ph': "जैसे, रामपुर, वारंगल",
        'tabs': ["🩺 लक्षण जाँचें", "💊 दवा की जानकारी", "📜 मेरा इतिहास"],
        't1_h': "अपनी समस्या बताएं",
        't1_c': "बोलें, टाइप करें या फोटो अपलोड करें।",
        'in_mode': "इनपुट मोड",
        'modes': ["🎤 आवाज़ रिकॉर्ड करें", "📝 टेक्स्ट टाइप करें", "📷 फोटो अपलोड करें"],
        'voice_lbl': "लक्षण रिकॉर्ड करें",
        'text_lbl': "लक्षणों का वर्णन करें...",
        'img_lbl': "फोटो अपलोड करें (घाव/त्वचा)",
        'img_p': "कोई दर्द या खुजली?",
        'analyze': "बीमारी की जाँच करें",
        'api_err': "API कुंजी आवश्यक है!",
        'loc_err': "कृपया स्थान दर्ज करें।",
        'spin_doc': "AI डॉक्टर से सलाह ले रहा है...",
        't2_h': "अपनी दवा जानें",
        'med_lbl': "दवा की फोटो अपलोड करें",
        'scan': "दवा स्कैन करें",
        'spin_med': "स्कैनिंग...",
        'hist_warn': "इतिहास देखने के लिए लॉगिन करें।",
        'no_hist': "कोई इतिहास नहीं मिला।",
        'season': "🌦️ मौसमी बीमारी चेतावनी",
    },
    'Telugu': {
        'title': " ఆరోగ్యమిత్ర",
        'profile': "👤 ప్రొఫైల్",
        'phone_lbl': "📱 ఫోన్ నంబర్",
        'note': "గమనిక: లొకేషన్ ఆన్ చేయండి.",
        'lang_sel': "భాషను ఎంచుకోండి",
        'loc_lbl': "📍 మీ గ్రామం/నగరం",
        'loc_ph': "ఉదా. రాంపూర్, వరంగల్",
        'tabs': ["🩺 లక్షణాలను తనిఖీ చేయండి", "💊 మందుల సమాచారం", "📜 నా చరిత్ర"],
        't1_h': "మీ సమస్యను చెప్పండి",
        't1_c': "మాట్లాడండి, టైప్ చేయండి లేదా ఫోటో అప్‌లోడ్ చేయండి.",
        'in_mode': "ఇన్‌పుట్ విధానం",
        'modes': ["🎤 వాయిస్ రికార్డ్", "📝 టైప్ చేయండి", "📷 ఫోటో అప్‌లోడ్"],
        'voice_lbl': "లక్షణాలను రికార్డ్ చేయండి",
        'text_lbl': "లక్షణాలను వివరించండి...",
        'img_lbl': "ఫోటో అప్‌లోడ్ చేయండి",
        'img_p': "నొప్పి లేదా దురద ఉందా?",
        'analyze': "వ్యాధిని విశ్లేషించండి",
        'api_err': "API కీ అవసరం!",
        'loc_err': "దయచేసి లొకేషన్ నమోదు చేయండి.",
        'spin_doc': "AI డాక్టర్‌ని సంప్రదిస్తోంది...",
        't2_h': "మీ మందులను తెలుసుకోండి",
        'med_lbl': "మందుల ఫోటో అప్‌లోడ్ చేయండి",
        'scan': "మందులను స్కాన్ చేయండి",
        'spin_med': "స్కానింగ్...",
        'hist_warn': "చరిత్రను చూడటానికి లాగిన్ అవ్వండి.",
        'no_hist': "చరిత్ర కనుగొనబడలేదు.",
        'season': "🌦️ కాలానుగుణ వ్యాధి హెచ్చరిక",
    },
    'Tamil': {
        'title': " ஆரோக்கியமித்ரா",
        'profile': "👤 சுயவிவரம்",
        'phone_lbl': "📱 தொலைபேசி எண்",
        'note': "குறிப்பு: இருப்பிடத்தை இயக்கவும்.",
        'lang_sel': "மொழியைத் தேர்ந்தெடுக்கவும்",
        'loc_lbl': "📍 உங்கள் ஊர்",
        'loc_ph': "எ.கா., ராம்பூர்",
        'tabs': ["🩺 அறிகுறிகள்", "💊 மருந்து தகவல்", "📜 வரலாறு"],
        't1_h': "உங்கள் பிரச்சனையைச் சொல்லுங்கள்",
        't1_c': "பேசவும், தட்டச்சு செய்யவும் அல்லது படம் எடுக்கவும்.",
        'in_mode': "உள்ளீட்டு முறை",
        'modes': ["🎤 குரல் பதிவு", "📝 தட்டச்சு", "📷 புகைப்படம்"],
        'voice_lbl': "அறிகுறிகளைப் பதிவுசெய்க",
        'text_lbl': "அறிகுறிகளை விவரிக்கவும்...",
        'img_lbl': "புகைப்படம் பதிவேற்றவும்",
        'img_p': "வலி உள்ளதா?",
        'analyze': "நோயை ஆராயுங்கள்",
        'api_err': "API விசை தேவை!",
        'loc_err': "இருப்பிடத்தை உள்ளிடவும்.",
        'spin_doc': "AI மருத்துவரை அணுகுகிறது...",
        't2_h': "மருந்து விவரம்",
        'med_lbl': "மருந்து புகைப்படம்",
        'scan': "ஸ்கேன் செய்யவும்",
        'spin_med': "ஸ்கேன் செய்கிறது...",
        'hist_warn': "வரலாற்றைக் காண உள்நுழையவும்.",
        'no_hist': "வரலாறு இல்லை.",
        'season': "🌦️ பருவகால நோய் எச்சரிக்கை",
    },
    'Kannada': {
        'title': "🏥 ಆರೋಗ್ಯಮಿತ್ರ",
        'profile': "👤 ಪ್ರೊಫೈಲ್",
        'phone_lbl': "📱 ಫೋನ್ ಸಂಖ್ಯೆ",
        'note': "ಸೂಚನೆ: ಸ್ಥಳ ಸೇವೆಯನ್ನು ಆನ್ ಮಾಡಿ.",
        'lang_sel': "ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ",
        'loc_lbl': "📍 ನಿಮ್ಮ ಊರು",
        'loc_ph': "ಉದಾ. ರಾಮಪುರ",
        'tabs': ["🩺 ರೋಗಲಕ್ಷಣಗಳು", "💊 ಔಷಧ ಮಾಹಿತಿ", "📜 ಇತಿಹಾಸ"],
        't1_h': "ನಿಮ್ಮ ಸಮಸ್ಯೆಯನ್ನು ತಿಳಿಸಿ",
        't1_c': "ಮಾತನಾಡಿ, ಟೈಪ್ ಮಾಡಿ ಅಥವಾ ಫೋಟೋ ಹಾಕಿ.",
        'in_mode': "ಇನ್‌ಪುಟ್ ವಿಧಾನ",
        'modes': ["🎤 ಧ್ವನಿ ರೆಕಾರ್ಡ್", "📝 ಟೈಪ್ ಮಾಡಿ", "📷 ಫೋಟೋ ಅಪ್‌ಲೋಡ್"],
        'voice_lbl': "ರೋಗಲಕ್ಷಣಗಳನ್ನು ರೆಕಾರ್ಡ್ ಮಾಡಿ",
        'text_lbl': "ರೋಗಲಕ್ಷಣಗಳನ್ನು ವಿವರಿಸಿ...",
        'img_lbl': "ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        'img_p': "ನೋವು ಇದೆಯೇ?",
        'analyze': "ರೋಗವನ್ನು ವಿಶ್ಲೇಷಿಸಿ",
        'api_err': "API ಕೀ ಅಗತ್ಯವಿದೆ!",
        'loc_err': "ಸ್ಥಳವನ್ನು ನಮೂದಿಸಿ.",
        'spin_doc': "AI ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಲಾಗುತ್ತಿದೆ...",
        't2_h': "ಔಷಧದ ಬಗ್ಗೆ ತಿಳಿಯಿರಿ",
        'med_lbl': "ಔಷಧದ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        'scan': "ಸ್ಕ್ಯಾನ್ ಮಾಡಿ",
        'spin_med': "ಸ್ಕ್ಯಾನಿಂಗ್...",
        'hist_warn': "ಇತಿಹಾಸ ನೋಡಲು ಲಾಗಿನ್ ಮಾಡಿ.",
        'no_hist': "ಇತಿಹಾಸ ಕಂಡುಬಂದಿಲ್ಲ.",
        'season': "🌦️ ಕಾಲೋಚಿತ ರೋಗ ಎಚ್ಚರಿಕೆ",
    }
}

# --- HELPER FUNCTIONS ---

def get_gemini_response(prompt, image=None, audio_file=None):
    """Handles communication with Gemini API (Text, Image, or Audio)."""
    if genai is None:
        return "Google Generative AI package is not installed. Please install 'google-generativeai'."
    api_key = st.session_state.get('api_key')
    if not api_key or api_key == "YOUR_API_KEY_HERE":
        return "⚠️ API Key missing. Please open app.py and replace 'YOUR_API_KEY_HERE' with your actual key."
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-3-flash-preview')
        
        content = [prompt]
        if image:
            content.append(image)
        if audio_file:
            # Upload audio to Gemini temporarily
            myfile = genai.upload_file(audio_file)
            content.append(myfile)
            
        response = model.generate_content(content)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

def text_to_speech(text, lang_code):
    """Converts text to audio for illiterate users."""
    if gTTS is None:
        return None
    try:
        # Map UI languages to ISO codes
        lang_map = {'English': 'en', 'Telugu': 'te', 'Hindi': 'hi', 'Tamil': 'ta', 'Kannada': 'kn'}
        iso = lang_map.get(lang_code, 'en')
        
        tts = gTTS(text=text, lang=iso, slow=False)
        audio_fp = io.BytesIO()
        tts.write_to_fp(audio_fp)
        return audio_fp
    except:
        return None


def run_ai_assistant_content_api(symptom_text: str, language: str = "English"):
    """Compatibility adapter used by app.py AI assistant section."""
    st.session_state['api_key'] = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or _load_api_key_from_env_file(".env")
    )
    prompt = f"""
    You are an AI health doctor assistant.
    Language: {language}
    User symptoms/query: {symptom_text}

    Return concise guidance with:
    - probable condition clues
    - immediate safe steps
    - food and precautions
    - when to see doctor
    """
    response = get_gemini_response(prompt)
    overview_text = response if isinstance(response, str) else str(response)
    return {
        "title": "AI Health Guidance",
        "overview": overview_text,
        "what_it_may_indicate": [],
        "what_to_do_now": [],
        "food_and_precautions": [],
        "when_to_seek_doctor": [],
        "images": [],
    }

def save_history(phone, summary):
    """Saves consultation summary to local DB."""
    if not phone: return
    conn = sqlite3.connect('rural_health.db')
    c = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"[{timestamp}] {summary} <hr>"
    
    c.execute("SELECT history FROM users WHERE phone=?", (phone,))
    data = c.fetchone()
    
    if data:
        new_hist = entry + data[0]
        c.execute("UPDATE users SET history=? WHERE phone=?", (new_hist, phone))
    else:
        c.execute("INSERT INTO users (phone, history) VALUES (?, ?)", (phone, entry))
    conn.commit()
    conn.close()


def _get_forecast_dataset_path() -> str | None:
    candidates = [
        "dataset3season.xlsx",
        "datasetmedi_sugg.xlsx",
        "dataset1.xlsx",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _build_forecast_artifacts(test_months: int = 6, forecast_horizon: int = 12):
    # Fast path: train directly with optimized pipeline and avoid file/plot export overhead.
    from speed import load_disease_dataset, train_fast_forecast_model

    return train_fast_forecast_model(
        raw_df=load_disease_dataset(file_candidates=["dataset3season.xlsx", "datasetmedi_sugg.xlsx", "dataset1.xlsx"]),
        test_months=test_months,
        forecast_horizon=forecast_horizon,
    )


def render_future_forecast_section() -> None:
    st.subheader("🔮 Future Forecast")
    c1, c2, c3 = st.columns([1, 1, 1.4])
    with c1:
        horizon = st.slider("Forecast Horizon (Months)", 6, 12, 12, key="bot_horizon")
    with c2:
        test_window = st.slider("Test Window (Months)", 3, 12, 6, key="bot_test_window")
    with c3:
        st.write("")
        run_now = st.button("Run Forecast", type="primary", use_container_width=True, key="bot_run_forecast")

    if run_now:
        try:
            with st.spinner("Training forecast models..."):
                st.session_state["bot_forecast_artifacts"] = _build_forecast_artifacts(
                    test_months=test_window,
                    forecast_horizon=horizon,
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Forecast failed: {exc}")
            return

    artifacts = st.session_state.get("bot_forecast_artifacts")
    if artifacts is None:
        st.info("Click 'Run Forecast' to generate predictions.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Best Model", artifacts.best_model_name)
    m2.metric("Highest Risk Season", artifacts.highest_risk_season)
    m3.metric("Forecast Rows", f"{len(artifacts.forecast_df):,}")

    st.markdown("**Top 3 Diseases Likely to Surge**")
    st.dataframe(artifacts.top3_diseases, use_container_width=True)

    st.markdown("**Top 3 High-Risk States**")
    st.dataframe(artifacts.top3_states, use_container_width=True)

    forecast_df = artifacts.forecast_df.copy()
    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"], errors="coerce")
    forecast_df = forecast_df.dropna(subset=["Date", "Disease", "PredictedCases"])

    if forecast_df.empty:
        st.info("No future forecast data available.")
        return

    st.markdown("**Future Disease Trend by Time (Interactive)**")
    disease_rank = (
        forecast_df.groupby("Disease", as_index=False)["PredictedCases"]
        .sum()
        .sort_values("PredictedCases", ascending=False)
    )
    disease_options = disease_rank.head(min(8, len(disease_rank)))["Disease"].tolist()
    selected = st.multiselect(
        "Future disease filter",
        options=disease_options,
        default=disease_options[: min(5, len(disease_options))],
        key="bot_future_disease_filter",
    )
    selected = selected or disease_options[: min(5, len(disease_options))]

    time_df = (
        forecast_df[forecast_df["Disease"].isin(selected)]
        .groupby(["Date", "Disease"], as_index=False)["PredictedCases"]
        .sum()
        .sort_values("Date")
    )
    if time_df.empty:
        st.warning("No rows after future disease filter.")
        return

    if alt is None:
        st.line_chart(
            time_df.pivot_table(index="Date", columns="Disease", values="PredictedCases", aggfunc="sum"),
            use_container_width=True,
        )
    else:
        line_chart = (
            alt.Chart(time_df)
            .mark_line(point=True, strokeWidth=3)
            .encode(
                x=alt.X("Date:T", title="Future Month"),
                y=alt.Y("PredictedCases:Q", title="Predicted Patients"),
                color=alt.Color("Disease:N", scale=alt.Scale(scheme="tableau20"), title="Disease"),
                tooltip=[
                    alt.Tooltip("Date:T", title="Month"),
                    alt.Tooltip("Disease:N", title="Disease"),
                    alt.Tooltip("PredictedCases:Q", title="Predicted Patients", format=",.0f"),
                ],
            )
            .properties(height=340, title="Future Disease Trend by Time")
            .interactive()
        )
        st.altair_chart(line_chart, use_container_width=True)


def render_patient_burden_analytics_section() -> None:
    st.subheader("🧠 Patient Burden Analytics")
    c1, c2, c3 = st.columns([1, 1, 1.4])
    with c1:
        horizon = st.slider("Forecast Horizon (Months)", 6, 12, 12, key="bot_analytics_horizon")
    with c2:
        test_window = st.slider("Test Window (Months)", 3, 12, 6, key="bot_analytics_test_window")
    with c3:
        st.write("")
        run_now = st.button("Run Forecast", type="primary", use_container_width=True, key="bot_run_analytics_forecast")

    if run_now:
        try:
            with st.spinner("Training forecast models..."):
                st.session_state["bot_forecast_artifacts"] = _build_forecast_artifacts(
                    test_months=test_window,
                    forecast_horizon=horizon,
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Forecast failed: {exc}")
            return

    artifacts = st.session_state.get("bot_forecast_artifacts")
    if artifacts is None:
        st.info("Click 'Run Forecast' to generate analytics.")
        return

    if not artifacts.prediction_summary.empty:
        summary = artifacts.prediction_summary.copy()
        summary["Date"] = pd.to_datetime(summary["Date"], errors="coerce")
        summary = summary.dropna(subset=["Date"])
        monthly = summary.assign(Month=summary["Date"].dt.to_period("M").astype(str)).groupby(
            "Month", as_index=False
        )["PredictedCases"].sum()
        st.markdown("**Monthly Burden (Predicted Cases)**")
        st.bar_chart(monthly.set_index("Month"), use_container_width=True)

        if not artifacts.forecast_df.empty:
            burden_df = artifacts.forecast_df.copy()
            burden_df["Date"] = pd.to_datetime(burden_df["Date"], errors="coerce")
            burden_df = burden_df.dropna(subset=["Date", "Disease", "PredictedCases"])
            burden_df["Month"] = burden_df["Date"].dt.to_period("M").astype(str)
            burden_df = (
                burden_df.groupby(["Month", "Disease"], as_index=False)["PredictedCases"]
                .sum()
                .sort_values(["Month", "PredictedCases"], ascending=[True, False])
            )

            if not burden_df.empty:
                st.markdown("**Disease-wise Patient Burden (Simple Plot)**")
                disease_options = burden_df["Disease"].drop_duplicates().tolist()
                selected_diseases = st.multiselect(
                    "Select disease types",
                    options=disease_options,
                    default=disease_options[: min(5, len(disease_options))],
                    key="bot_burden_disease_filter",
                )
                selected_diseases = selected_diseases or disease_options[: min(5, len(disease_options))]
                view_df = burden_df[burden_df["Disease"].isin(selected_diseases)].copy()

                if alt is None:
                    st.line_chart(
                        view_df.pivot_table(index="Month", columns="Disease", values="PredictedCases", aggfunc="sum"),
                        use_container_width=True,
                    )
                else:
                    simple_line = (
                        alt.Chart(view_df)
                        .mark_line(point=True)
                        .encode(
                            x=alt.X("Month:N", title="Month"),
                            y=alt.Y("PredictedCases:Q", title="Patient Count"),
                            color=alt.Color("Disease:N", title="Disease Type"),
                            tooltip=[
                                alt.Tooltip("Month:N", title="Month"),
                                alt.Tooltip("Disease:N", title="Disease"),
                                alt.Tooltip("PredictedCases:Q", title="Patient Count", format=",.0f"),
                            ],
                        )
                        .properties(height=320)
                        .interactive()
                    )
                    st.altair_chart(simple_line, use_container_width=True)

    if not artifacts.forecast_df.empty and "RiskLevel" in artifacts.forecast_df.columns:
        risk_counts = artifacts.forecast_df["RiskLevel"].value_counts().rename_axis("Risk").reset_index(
            name="Count"
        )
        st.markdown("**Risk Distribution**")
        st.dataframe(risk_counts, use_container_width=True)

    st.markdown("**Yearly Projection**")
    st.dataframe(artifacts.next_year_forecast, use_container_width=True)

# --- MAIN APP ---

def main():
    # 0. Language Setup
    if 'lang' not in st.session_state: st.session_state['lang'] = 'English'
    lang_code = st.session_state['lang']
    t = TRANSLATIONS.get(lang_code, TRANSLATIONS['English'])

    # 1. Sidebar: Login & Settings
    with st.sidebar:
        st.title(t['profile'])
        
        # --- API KEY CONFIGURATION ---
        st.session_state['api_key'] = (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or _load_api_key_from_env_file(".env")
        )
        
        phone = st.text_input(t['phone_lbl'], placeholder="9876543210")
        st.session_state['phone'] = phone
        
        st.info(t['note'])

    # 2. Main Header & Language Selection
    # Header Layout with Logo
    col_head1, col_head2 = st.columns([0.12, 0.88])
    with col_head1:
        # Circular Logo Image
        logo_path = "logo image.jpeg"
        if os.path.exists(logo_path):
            with open(logo_path, "rb") as f:
                img_data = base64.b64encode(f.read()).decode()
            img_src = f"data:image/jpeg;base64,{img_data}"
        else:
            img_src = "https://cdn-icons-png.flaticon.com/512/3063/3063822.png"

        st.markdown(
            f"""
            <img src="{img_src}" 
                 style="width: 70px; height: 70px; border-radius: 50%; border: 3px solid #2e7d32; object-fit: cover;">
            """, unsafe_allow_html=True
        )
    with col_head2:
        st.title(t['title'])
    
    col_lang, col_loc = st.columns([1, 1])
    with col_lang:
        languages = ['English', 'Hindi', 'Telugu', 'Tamil', 'Kannada']
        selected_lang = st.selectbox(
            t['lang_sel'], 
            languages,
            index=languages.index(lang_code)
        )
        if selected_lang != lang_code:
            st.session_state['lang'] = selected_lang
            st.rerun()

    with col_loc:
        location = st.text_input(t['loc_lbl'], placeholder=t['loc_ph'])

    nav_sections = [
        "🏠 Dashboard Overview",
        "🔮 Future Forecast",
        "🧠 Patient Burden Analytics",
    ]
    st.markdown("### Navigation")
    active_section = st.radio(
        "Navigation",
        nav_sections,
        horizontal=True,
        label_visibility="collapsed",
        key="bot_navigation",
    )

    if active_section == "🔮 Future Forecast":
        render_future_forecast_section()
        return
    if active_section == "🧠 Patient Burden Analytics":
        render_patient_burden_analytics_section()
        return

    # 3. Main Features Tabs
    tab1, tab2, tab3 = st.tabs(t['tabs'])

    # --- TAB 1: SYMPTOM CHECKER (Voice/Image/Text) ---
    with tab1:
        st.subheader(t['t1_h'])
        st.caption(t['t1_c'])
        
        # Input Methods (Buttons instead of Radio)
        if 'input_mode' not in st.session_state:
            st.session_state['input_mode'] = t['modes'][0]
            
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button(t['modes'][0], key="m_voice"): st.session_state['input_mode'] = t['modes'][0]
        with c2:
            if st.button(t['modes'][1], key="m_text"): st.session_state['input_mode'] = t['modes'][1]
        with c3:
            if st.button(t['modes'][2], key="m_img"): st.session_state['input_mode'] = t['modes'][2]
        
        input_type = st.session_state['input_mode']
        st.markdown(f"*Selected Mode:* {input_type}")
        
        user_prompt = ""
        user_image = None
        user_audio = None
        
        # Map translated modes back to logic (0: Voice, 1: Text, 2: Image)
        if input_type == t['modes'][0]: # Voice
            audio_val = st.audio_input(t['voice_lbl'])
            if audio_val:
                # Save to temp file for Gemini
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(audio_val.read())
                    user_audio = tmp.name
        
        elif input_type == t['modes'][1]: # Text
            user_prompt = st.text_area(t['text_lbl'])
            
        elif input_type == t['modes'][2]: # Image
            img_file = st.file_uploader(t['img_lbl'], type=['jpg','png'])
            if img_file:
                user_image = Image.open(img_file)
                st.image(user_image, width=200)
                user_prompt = st.text_input(t['img_p'])

        # Analyze Button
        if st.button(t['analyze']):
            if not st.session_state.get('api_key'):
                st.error(t['api_err'])
            elif not location:
                st.warning(t['loc_err'])
            else:
                with st.spinner(t['spin_doc']):
                    # Construct Prompt
                    base_prompt = f"""
                    Act as a senior medical consultant for Arogyamitra. Patient Location: {location}.
                    Language: {lang_code}.
                    
                    Analyze the input (Audio/Text/Image) and provide a premium, structured report in {lang_code}.
                    
                    Sections (Use Emojis):
                    1. 🩺 *Diagnosis & Risk*: (Use 🟢/🟡/🔴).
                    2. 🚑 *Immediate Action*: What to do now.
                    3. 💊 *Medication & Remedies*: Generic meds (if safe) + Home remedies.
                    4. 🥗 *Dietary Advice*: Food to eat/avoid.
                    5. 👨‍⚕️ *Specialist*: Who to consult in {location}.
                    
                    ⚠️ *Disclaimer*: Consult a real doctor for serious issues.
                    
                    Keep language simple for villagers.
                    """
                    
                    if user_prompt: base_prompt += f"\nPatient Notes: {user_prompt}"
                    
                    response = get_gemini_response(base_prompt, user_image, user_audio)
                    
                    # Display Text
                    st.markdown(f"<div class='report-card'>{response}</div>", unsafe_allow_html=True)
                    
                    # Play Audio
                    audio_bytes = text_to_speech(response, lang_code)
                    if audio_bytes:
                        st.audio(audio_bytes, format='audio/mp3')
                    
                    # Save History
                    save_history(st.session_state.get('phone'), f"Symptom Check ({input_type})")
                    
                    # Cleanup temp audio
                    if user_audio: os.remove(user_audio)

    # --- TAB 2: MEDICINE SCANNER ---
    with tab2:
        st.subheader(t['t2_h'])
        med_img = st.file_uploader(t['med_lbl'], type=['jpg','png'], key="med")
        
        if med_img and st.button(t['scan']):
            with st.spinner(t['spin_med']):
                image = Image.open(med_img)
                st.image(image, width=200)
                
                prompt = f"""
                Identify this medicine. Language: {lang_code}.
                Explain: 1. Name 2. Use 3. Dosage Warning 4. Side Effects.
                Keep it simple.
                """
                res = get_gemini_response(prompt, image=image)
                st.markdown(f"<div class='report-card'>{res}</div>", unsafe_allow_html=True)
                
                audio_bytes = text_to_speech(res, lang_code)
                if audio_bytes: st.audio(audio_bytes, format='audio/mp3')

    # --- TAB 3: HISTORY ---
    with tab3:
        if st.session_state.get('phone'):
            conn = sqlite3.connect('rural_health.db')
            c = conn.cursor()
            c.execute("SELECT history FROM users WHERE phone=?", (st.session_state['phone'],))
            data = c.fetchone()
            conn.close()
            if data:
                st.markdown(data[0], unsafe_allow_html=True)
            else:
                st.info(t['no_hist'])
        else:
            st.warning(t['hist_warn'])

    # --- SEASONAL FOOTER ---
    st.markdown("---")
    if st.button(t['season']):
        month = datetime.datetime.now().strftime("%B")
        prompt = f"In {month}, what diseases are common in rural India? Give 3 precautions in {lang_code}."
        st.info(get_gemini_response(prompt))

if __name__ == "__main__":
    main()
