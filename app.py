
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title="IntelliTriage | Emergency Care",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# LOAD MODEL
# --------------------------------
saved_data = joblib.load("IntelliTriage_Model.pkl")

model = saved_data["model"]
preprocessor = saved_data["preprocessor"]
features = saved_data["features"]

# --------------------------------
# CUSTOM CSS
# --------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #f3f7fb;
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background-color: #123b63;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-header {
    background: linear-gradient(120deg, #123b63, #078b91);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.main-header h1 {
    color: white;
    font-size: 36px;
    margin: 0;
}

.main-header p {
    color: #e5f5f8;
    margin-bottom: 0;
}

.section-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e1eaf1;
    margin-bottom: 15px;
}

.section-card h3 {
    color: #164766;
}

.result-card {
    background: white;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #dce8ef;
}

.footer {
    text-align: center;
    color: #718096;
    padding: 25px;
    font-size: 13px;
}

.stButton button {
    background: #087e8b;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    background: #075d68;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR
# --------------------------------
with st.sidebar:
    st.markdown("# 🏥 IntelliTriage")
    st.markdown("Emergency Care System")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "About IntelliTriage"]
    )

    st.markdown("---")
    st.caption("AI-Based Patient Triage")
    st.caption("Academic Project | B.Tech CSE")

# --------------------------------
# ESI DETAILS
# --------------------------------
esi_details = {
    1: ("Resuscitation", "#d62828",
        "Immediate life-saving intervention required"),
    2: ("Emergent", "#e85d04",
        "High-risk or time-sensitive condition"),
    3: ("Urgent", "#e0a000",
        "Needs timely emergency assessment"),
    4: ("Less Urgent", "#087e8b",
        "Lower urgency assessment"),
    5: ("Non-Urgent", "#2e8b57",
        "Lower urgency assessment")
}

# ================================================
# DASHBOARD
# ================================================
if page == "Dashboard":

    st.markdown("""
    <div class="main-header">
        <h1>🏥 IntelliTriage</h1>
        <p>AI-Powered Emergency Department Patient Triage Prediction</p>
        <p>Clinical Assessment &nbsp; • &nbsp;
        Vital Signs Monitoring &nbsp; • &nbsp; ESI Prediction</p>
    </div>
    """, unsafe_allow_html=True)

    # Dashboard information
    a, b, c = st.columns(3)

    a.info("🩺 Patient Assessment")
    b.info("❤️ Vital Signs Monitoring")
    c.info("🤖 ML-Based Prediction")

    st.markdown("## Patient Assessment")
    st.caption("Enter patient information and vital signs below.")

    # --------------------------------
    # PATIENT FORM
    # --------------------------------
    with st.form("patient_form"):

        st.markdown("### 👤 Basic Patient Details")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Patient Age (years)",
                min_value=0,
                max_value=120,
                value=30
            )

        with col2:
            sex = st.selectbox(
                "Gender",
                ["M", "F"]
            )

        st.markdown("---")
        st.markdown("### ❤️ Vital Signs")

        col1, col2, col3 = st.columns(3)

        with col1:
            systolic_bp = st.number_input(
                "Systolic BP (mmHg)",
                min_value=50,
                max_value=250,
                value=120
            )

            heart_rate = st.number_input(
                "Heart Rate (bpm)",
                min_value=20,
                max_value=250,
                value=80
            )

        with col2:
            diastolic_bp = st.number_input(
                "Diastolic BP (mmHg)",
                min_value=20,
                max_value=150,
                value=80
            )

            respiratory_rate = st.number_input(
                "Respiratory Rate (/min)",
                min_value=5,
                max_value=60,
                value=18
            )

        with col3:
            temperature_c = st.number_input(
                "Body Temperature (°C)",
                min_value=25.0,
                max_value=45.0,
                value=36.9,
                step=0.1
            )

            spo2 = st.number_input(
                "SpO2 (%)",
                min_value=50,
                max_value=100,
                value=98
            )

        st.markdown("---")
        st.markdown("### 🩹 Pain Assessment")

        pain_score = st.slider(
            "Pain Score",
            min_value=0,
            max_value=10,
            value=3,
            help="0 = No pain, 10 = Severe pain"
        )

        st.caption("0: No pain     |     10: Severe pain")

        st.markdown("---")

        submitted = st.form_submit_button(
            "🔍 ANALYZE PATIENT & PREDICT ESI"
        )

    # --------------------------------
    # PREDICTION
    # --------------------------------
    if submitted:

        # Convert Celsius to Kelvin for the trained model
        temperature_k = temperature_c + 273.15

        input_data = pd.DataFrame([{
            "age": age,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "heart_rate": heart_rate,
            "respiratory_rate": respiratory_rate,
            "temperature": temperature_k,
            "spo2": spo2,
            "pain_score": pain_score,
            "sex": sex
        }])[features]

        processed_data = preprocessor.transform(input_data)

        prediction = int(model.predict(processed_data)[0])
        probabilities = model.predict_proba(processed_data)[0]

        confidence = max(probabilities) * 100

        label, color, description = esi_details[prediction]

        st.markdown("---")
        st.markdown("## 📋 AI Prediction Results")

        st.markdown(f"""
        <div class="result-card">
            <p style="color:#526579;font-size:18px;">
                Predicted Emergency Severity Index
            </p>
            <h1 style="font-size:65px;color:{color};">
                ESI Level {prediction}
            </h1>
            <h2 style="color:{color};">{label}</h2>
            <p style="color:#526579;">{description}</p>
            <h3 style="color:#164766;">
                Model Confidence: {confidence:.2f}%
            </h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 📊 Class-wise Prediction Probability")

        probability_df = pd.DataFrame({
            "ESI Level": [
                f"ESI {int(i)}" for i in model.classes_
            ],
            "Probability (%)": probabilities * 100
        })

        st.bar_chart(
            probability_df.set_index("ESI Level"),
            y="Probability (%)"
        )

        # --------------------------------
        # INPUT SUMMARY
        # --------------------------------
        st.markdown("### 📝 Patient Input Summary")

        summary1, summary2, summary3 = st.columns(3)

        summary1.metric("Age", f"{age} years")
        summary2.metric("Temperature", f"{temperature_c:.1f} °C")
        summary3.metric("Pain Score", f"{pain_score}/10")

        st.warning(
            "Academic prototype only. This model is not clinically "
            "validated and must not be used for real patient triage, "
            "diagnosis or treatment decisions. Actual emergency "
            "assessment must be performed by qualified medical staff."
        )

# ================================================
# ABOUT PAGE
# ================================================
elif page == "About IntelliTriage":

    st.markdown("""
    <div class="main-header">
        <h1>About IntelliTriage</h1>
        <p>Intelligent Emergency Department Triage Prediction System</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🎯 Project Overview")

    st.write("""
    IntelliTriage is an academic machine-learning project designed
    to explore Emergency Department patient triage prediction.

    The system analyzes patient demographic information and vital
    signs to predict an Emergency Severity Index (ESI) level
    from 1 to 5.
    """)

    st.markdown("## ⚙️ Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        - Python
        - Pandas
        - Scikit-learn
        - Random Forest Classifier
        """)

    with col2:
        st.markdown("""
        - Streamlit
        - NumPy
        - Joblib
        - Machine Learning
        """)

    st.markdown("## 🚑 ESI Classification")

    for level, (name, color, description) in esi_details.items():
        st.markdown(
            f"<h4 style='color:{color};'>ESI {level} - {name}</h4>"
            f"<p>{description}</p>",
            unsafe_allow_html=True
        )

    st.info(
        "This project is an educational prototype, not a clinically "
        "validated medical system."
    )

# --------------------------------
# FOOTER
# --------------------------------
st.markdown("""
<div class="footer">
    <b>IntelliTriage</b><br>
    AI-Based Emergency Department Patient Triage Prediction<br>
    B.Tech CSE | Data Mining Project
</div>
""", unsafe_allow_html=True)
