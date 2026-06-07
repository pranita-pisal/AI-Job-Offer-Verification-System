# AI-Powered Job Offer Verification System

## Overview

The AI-Powered Job Offer Verification System is a machine learning application that helps users assess the risk of fraudulent job offers.

The system can analyze:

* Job descriptions
* Job offer PDFs
* Screenshots of emails, LinkedIn messages, or recruitment messages

It uses Natural Language Processing (NLP), OCR, and XGBoost to provide an AI-based fraud risk assessment along with explainable trust and risk indicators.

---

## Problem Statement

Many students and job seekers receive internship and job opportunities through:

* Email
* LinkedIn
* WhatsApp
* Telegram

Some of these opportunities may be fraudulent.

This project helps users evaluate job offers by automatically extracting text and identifying suspicious patterns.

---

## Features

### PDF Analysis

Upload job offer PDFs and automatically extract text for analysis.

### Screenshot Analysis

Upload screenshots of recruitment messages.

The system uses OCR (Tesseract) to extract text from images.

### AI Risk Assessment

Uses an XGBoost model trained on 17,880 job postings to estimate fraud risk.

### Trust Signals

Detects positive indicators such as:

* Internship details
* Start date
* Duration
* Professional communication
* Company website

### Risk Factors

Detects suspicious indicators such as:

* Public email domains
* No experience required
* Easy money offers
* Weekly payment promises
* Requests for bank details

### Recommendation Engine

Provides recommendations based on the assessed fraud risk level.

---

## Tech Stack

* Python
* Streamlit
* XGBoost
* TF-IDF Vectorization
* OCR (Tesseract)
* PDFPlumber
* Scikit-Learn
* Pandas
* NumPy

---

## Dataset

* Total Job Postings: 17,880
* Fraudulent Job Postings: 866

The dataset was used to train an XGBoost classifier for fraud detection.

---

## Model Performance

| Metric       | Score  |
| ------------ | ------ |
| Accuracy     | 98.46% |
| Fraud Recall | 77%    |
| F1 Score     | 83%    |

---

## Project Workflow

```text
PDF / Screenshot / Text Input
            |
            v
Text Extraction
(PDFPlumber / OCR)
            |
            v
Text Cleaning
            |
            v
TF-IDF Vectorization
            |
            v
XGBoost Model
            |
            v
Risk Assessment
            |
            v
Trust Signals + Risk Factors
            |
            v
Recommendation
```

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd Fake-Job-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Screenshots

### Home Page

(Add screenshot here)

### PDF Analysis

(Add screenshot here)

### Screenshot OCR Analysis

(Add screenshot here)

---

## Future Enhancements

* Company website verification
* Domain reputation analysis
* Email header analysis
* Resume-job matching
* Cloud deployment

---

## Author

Pranita Pisal

Machine Learning & Data Science Enthusiast

