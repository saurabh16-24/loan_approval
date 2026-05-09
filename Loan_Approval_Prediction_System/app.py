# ============================================================
# Loan Approval Prediction System - Modern Streamlit Dashboard
# Part 1: Imports, Configuration, Styling, and Model Loading
# Save this file as: Loan_Approval_Prediction_System/dashboard/app.py
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Loan Approval Prediction System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------
# Custom CSS for Modern Glassmorphism UI
# ------------------------------------------------------------
st.markdown("""
<style>
/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
    color: white;
}

/* Header */
.main-header {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    padding: 2rem;
    border-radius: 24px;
    color: white;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.25);
    margin-bottom: 1.5rem;
}

/* Glass cards */
.glass-card {
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 20px;
    padding: 1.5rem;
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: 0 8px 32px rgba(0,0,0,0.25);
    margin-bottom: 1rem;
}

/* Result cards */
.success-card {
    background: linear-gradient(135deg, #059669, #10b981);
    padding: 1.5rem;
    border-radius: 20px;
    color: white;
    text-align: center;
    font-size: 1.5rem;
    font-weight: bold;
    box-shadow: 0 8px 24px rgba(16,185,129,0.35);
}

.error-card {
    background: linear-gradient(135deg, #dc2626, #ef4444);
    padding: 1.5rem;
    border-radius: 20px;
    color: white;
    text-align: center;
    font-size: 1.5rem;
    font-weight: bold;
    box-shadow: 0 8px 24px rgba(239,68,68,0.35);
}

/* KPI cards */
.metric-card {
    background: rgba(255, 255, 255, 0.07);
    border-radius: 18px;
    padding: 1.2rem;
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.12);
}

.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #60a5fa;
}

.metric-label {
    font-size: 0.95rem;
    color: #cbd5e1;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111827;
}

/* Buttons */
.stButton > button {
    width: 100%;
    border-radius: 12px;
    height: 3rem;
    font-size: 1rem;
    font-weight: 600;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8;
    margin-top: 2rem;
    padding: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Header Section
# ------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🏦 Loan Approval Prediction System</h1>
    <p style="font-size: 1.1rem; margin-top: 0.5rem;">
        AI-Powered Credit Risk Assessment Dashboard
    </p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Locate and Load Saved Model
# ------------------------------------------------------------
# app.py lives at the project root (Loan_Approval_Prediction_System/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(CURRENT_DIR, "models", "best_model.pkl")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file not found at:\n{MODEL_PATH}\n\n"
            "Please run the Jupyter Notebook first to train and save the model."
        )
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()

# ------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------
def predict_application(application_dict):
    """
    Returns:
        prediction (0 or 1)
        probability (float, probability of approval)
    """
    input_df = pd.DataFrame([application_dict])

    # Handle Naive Bayes tuple model format
    if isinstance(model, tuple):
        preprocessor, nb_model = model
        transformed = preprocessor.transform(input_df)
        transformed = (
            transformed.toarray()
            if hasattr(transformed, "toarray")
            else transformed
        )
        prediction = nb_model.predict(transformed)[0]
        probability = nb_model.predict_proba(transformed)[0][1]
    else:
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

    return int(prediction), float(probability)


def get_risk_level(probability):
    """
    Converts approval probability into a qualitative risk level.
    """
    if probability >= 0.80:
        return "Low Risk 🟢"
    elif probability >= 0.50:
        return "Medium Risk 🟡"
    else:
        return "High Risk 🔴"
    # ============================================================
# Part 2: Sidebar Input Form and Prediction Trigger
# Append this code directly below Part 1 in app.py
# ============================================================

# ------------------------------------------------------------
# Sidebar - Applicant Input Form
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📝 Applicant Details")
    st.markdown("Enter the applicant's financial and personal information.")

    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])

    applicant_income = st.number_input(
        "Applicant Income (₹ per month)",
        min_value=0,
        value=15000,
        step=500
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income (₹ per month)",
        min_value=0,
        value=5000,
        step=500
    )

    loan_amount = st.number_input(
        "Loan Amount (in thousands)",
        min_value=1,
        value=200,
        step=10
    )

    loan_term = st.selectbox(
        "Loan Term (months)",
        [120, 180, 240, 300, 360]
    )

    credit_history = st.selectbox(
        "Credit History",
        [1, 0],
        format_func=lambda x: "Good (1)" if x == 1 else "Poor (0)"
    )

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

    st.markdown("---")

    predict_button = st.button("🔮 Predict Loan Approval")

# ------------------------------------------------------------
# Prepare Input Data Dictionary
# ------------------------------------------------------------
application_data = {
    "Gender": gender,
    "Married": married,
    "Dependents": dependents,
    "Education": education,
    "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income,
    "CoapplicantIncome": coapplicant_income,
    "LoanAmount": loan_amount,
    "Loan_Amount_Term": loan_term,
    "Credit_History": credit_history,
    "Property_Area": property_area
}

# ------------------------------------------------------------
# Top KPI Cards (Always Visible)
# ------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

total_income = applicant_income + coapplicant_income
emi_ratio = (loan_amount * 1000) / max(total_income, 1)
credit_score_display = "Excellent" if credit_history == 1 else "Weak"
profile_type = (
    "Strong Profile"
    if credit_history == 1 and applicant_income >= 10000
    else "Average Profile"
)

with col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">₹{total_income:,.0f}</div>
            <div class="metric-label">Total Monthly Income</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{loan_amount:,}K</div>
            <div class="metric-label">Requested Loan</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{credit_score_display}</div>
            <div class="metric-label">Credit History</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col4:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{profile_type}</div>
            <div class="metric-label">Applicant Profile</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ------------------------------------------------------------
# Trigger Prediction
# ------------------------------------------------------------
if predict_button:
    prediction, probability = predict_application(application_data)

    approval_text = "Loan Approved ✅" if prediction == 1 else "Loan Rejected ❌"
    risk_level = get_risk_level(probability)

    st.session_state["prediction"] = prediction
    st.session_state["probability"] = probability
    st.session_state["approval_text"] = approval_text
    st.session_state["risk_level"] = risk_level
    st.session_state["application_data"] = application_data
    
    # python id="z8f7n2"
# ============================================================
# Part 3: Results Dashboard, Charts, and Download Report
# Append this code directly below Part 2 in app.py
# ============================================================

# ------------------------------------------------------------
# Display Results if Prediction Has Been Made
# ------------------------------------------------------------
if "prediction" in st.session_state:
    prediction = st.session_state["prediction"]
    probability = st.session_state["probability"]
    approval_text = st.session_state["approval_text"]
    risk_level = st.session_state["risk_level"]
    application_data = st.session_state["application_data"]

    # --------------------------------------------------------
    # Result Banner
    # --------------------------------------------------------
    if prediction == 1:
        st.markdown(
            f"""
            <div class="success-card">
                🎉 {approval_text}
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class="error-card">
                ⚠️ {approval_text}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    # --------------------------------------------------------
    # Two-Column Layout
    # --------------------------------------------------------
    left_col, right_col = st.columns([1, 1])

    # --------------------------------------------------------
    # Left Column - Gauge Chart
    # --------------------------------------------------------
    with left_col:
        st.markdown(
            '<div class="glass-card"><h3>📈 Approval Probability</h3></div>',
            unsafe_allow_html=True
        )

        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%"},
                title={"text": "Approval Chance"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2563eb"},
                    "steps": [
                        {"range": [0, 50], "color": "#fee2e2"},
                        {"range": [50, 80], "color": "#fef3c7"},
                        {"range": [80, 100], "color": "#dcfce7"}
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 4},
                        "thickness": 0.75,
                        "value": probability * 100
                    }
                }
            )
        )

        gauge_fig.update_layout(
            height=350,
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white")
        )

        st.plotly_chart(gauge_fig, use_container_width=True)

    # --------------------------------------------------------
    # Right Column - Summary
    # --------------------------------------------------------
    with right_col:
        st.markdown(
            '<div class="glass-card"><h3>📋 Decision Summary</h3></div>',
            unsafe_allow_html=True
        )

        st.metric("Approval Probability", f"{probability:.2%}")
        st.metric("Risk Level", risk_level)
        st.metric("Decision Time", datetime.now().strftime("%H:%M:%S"))

        # Risk explanation
        if probability >= 0.80:
            st.success(
                "Excellent applicant profile with very high approval potential."
            )
        elif probability >= 0.50:
            st.warning(
                "Moderate profile. Approval depends on additional evaluation."
            )
        else:
            st.error(
                "High-risk profile with a low probability of approval."
            )

    # --------------------------------------------------------
    # Feature Contribution Chart (Heuristic Visualization)
    # --------------------------------------------------------
    st.markdown(
        '<div class="glass-card"><h3>📊 Key Factors Influencing the Decision</h3></div>',
        unsafe_allow_html=True
    )

    feature_scores = {
        "Credit History": 40 if application_data["Credit_History"] == 1 else 5,
        "Applicant Income": min(
            application_data["ApplicantIncome"] / 500, 30
        ),
        "Coapplicant Income": min(
            application_data["CoapplicantIncome"] / 500, 15
        ),
        "Loan Amount": max(
            30 - application_data["LoanAmount"] / 20, 5
        ),
        "Education": 10 if application_data["Education"] == "Graduate" else 5,
        "Property Area": (
            8 if application_data["Property_Area"] == "Semiurban"
            else 6
        )
    }

    feature_df = pd.DataFrame({
        "Feature": list(feature_scores.keys()),
        "Score": list(feature_scores.values())
    }).sort_values("Score", ascending=True)

    bar_fig = px.bar(
        feature_df,
        x="Score",
        y="Feature",
        orientation="h",
        text="Score"
    )

    bar_fig.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white")
    )

    st.plotly_chart(bar_fig, use_container_width=True)

    # --------------------------------------------------------
    # Input Data Preview
    # --------------------------------------------------------
    with st.expander("📄 View Submitted Application Data"):
        preview_df = pd.DataFrame(
            list(application_data.items()),
            columns=["Field", "Value"]
        )
        st.dataframe(preview_df, use_container_width=True)

    # --------------------------------------------------------
    # Download Prediction Report
    # --------------------------------------------------------
    report_text = f"""
Loan Approval Prediction Report
========================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Decision: {approval_text}
Approval Probability: {probability:.2%}
Risk Level: {risk_level}

Applicant Details
----------------------------------------
{preview_df.to_string(index=False)}
"""

    st.download_button(
        label="📥 Download Prediction Report",
        data=report_text,
        file_name="loan_prediction_report.txt",
        mime="text/plain"
    )

# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Built with ❤️ using Streamlit, Plotly, and Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)

