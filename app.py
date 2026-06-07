import streamlit as st
import pickle
import re
import pdfplumber
from PIL import Image
import pytesseract

# =========================
# Load Model & Vectorizer
# =========================

model = pickle.load(open("models/model.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))

# =========================
# Text Cleaning
# =========================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


# =========================
# PDF Text Extraction
# =========================

def extract_text_from_pdf(uploaded_file):

    text = ""

    with pdfplumber.open(uploaded_file) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text


# =========================
# OCR Image Extraction
# =========================

def extract_text_from_image(uploaded_image):

    image = Image.open(uploaded_image)

    text = pytesseract.image_to_string(image)

    return text


# =========================
# Email Risk Detection
# =========================

def check_email_risk(email):

    suspicious_domains = [
        "gmail.com",
        "yahoo.com",
        "hotmail.com",
        "outlook.com"
    ]

    if "@" not in email:
        return False

    domain = email.split("@")[1].lower()

    return domain in suspicious_domains


# =========================
# Risk Factors
# =========================

def detect_risk_factors(job_text, recruiter_email):

    risk_factors = []

    if check_email_risk(recruiter_email):
        risk_factors.append("Public email domain used")

    text = job_text.lower()

    keywords = [
        "no experience",
        "urgent hiring",
        "easy money",
        "bank details",
        "weekly payment",
        "guaranteed income"
    ]

    for keyword in keywords:

        if keyword in text:
            risk_factors.append(keyword)

    return risk_factors


# =========================
# Trust Signals
# =========================

def detect_trust_signals(job_text):

    trust_signals = []

    text = job_text.lower()

    if "internship" in text:
        trust_signals.append("Internship details found")

    if "start date" in text:
        trust_signals.append("Start date specified")

    if "month" in text or "months" in text:
        trust_signals.append("Duration specified")

    if "thank you" in text:
        trust_signals.append("Professional communication detected")
    
    if ".com" in text or "www." in text:
        trust_signals.append("Company website detected")

    return trust_signals


# =========================
# UI
# =========================

st.title("🔍 AI-Powered Job Offer Verification System")

st.sidebar.title("About System")

st.sidebar.info(
    """
AI Job Offer Verification System

Features:
• PDF Analysis
• Screenshot Analysis
• OCR Text Extraction
• XGBoost Fraud Detection
• Risk Assessment
• Trust & Risk Indicators

Dataset Size: 17,880 Jobs
Fraudulent Jobs: 866

Technologies:
• Python
• XGBoost
• TF-IDF
• OCR (Tesseract)
• PDFPlumber
• Streamlit
"""
)

# =========================
# Model Metrics
# =========================

st.markdown("### Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", "98.46%")
col2.metric("Fraud Recall", "77%")
col3.metric("F1 Score", "83%")

st.write(
    "Upload a PDF, screenshot, or enter job details to assess potential recruitment fraud risks."
)

# =========================
# Inputs
# =========================

recruiter_email = st.text_input("Recruiter Email")

uploaded_pdf = st.file_uploader(
    "Upload Job Offer PDF",
    type=["pdf"]
)

uploaded_image = st.file_uploader(
    "Upload Screenshot",
    type=["png", "jpg", "jpeg"]
)

job_text = ""

if uploaded_pdf is not None:

    job_text = extract_text_from_pdf(uploaded_pdf)

    st.text_area(
        "Extracted PDF Text",
        job_text,
        height=250
    )

elif uploaded_image is not None:

    job_text = extract_text_from_image(uploaded_image)

    st.text_area(
        "Extracted Image Text",
        job_text,
        height=250
    )

else:

    job_text = st.text_area(
        "Job Description",
        height=200
    )

# =========================
# Prediction
# =========================

if st.button("Analyze Document"):

    if job_text.strip() == "":

        st.warning(
            "Please upload a document or enter job details."
        )

    else:

        cleaned = clean_text(job_text)

        vector = tfidf.transform([cleaned])

        probability = model.predict_proba(vector)[0][1]

        risk_factors = detect_risk_factors(
            job_text,
            recruiter_email
        )

        trust_signals = detect_trust_signals(
            job_text
        )

        email_risk = check_email_risk(
            recruiter_email
        )

        if email_risk:

            probability = min(
                probability + 0.15,
                1.0
            )

            st.warning(
                "⚠ Recruiter is using a public email domain (Gmail/Yahoo/Hotmail/Outlook)"
            )

        st.progress(float(probability))

        st.write(
            f"### AI Risk Assessment Score: {probability:.2%}"
        )

        # Confidence Level

        if probability < 0.30:

            st.info("Confidence Level: Low Fraud Risk")

        elif probability < 0.70:

            st.info("Confidence Level: Medium Fraud Risk")

        else:

            st.info("Confidence Level: High Fraud Risk")

        # Risk Factors

        if risk_factors:

            st.subheader("⚠ Risk Factors Detected")

            for factor in risk_factors:

                st.write(f"• {factor}")

        # Trust Signals

        if trust_signals:

            st.subheader("✅ Trust Signals")

            for signal in trust_signals:

                st.success(signal)

        # Recommendation

        st.subheader("Recommendation")

        if probability >= 0.70:

            st.error("🔴 High Risk Document")

            st.error(
                "This document shows strong similarity to known fraudulent job postings. Proceed with extreme caution and independently verify the company."
            )

        elif probability >= 0.40:

            st.warning("🟠 Medium Risk Document")

            st.warning(
                "This document contains suspicious indicators. Verify company details, recruiter identity, and website before proceeding."
            )

        else:

            st.success("🟢 Low Risk Document")

            st.success(
                "This document appears to have low fraud indicators. However, always verify company information before accepting any offer."
            )
