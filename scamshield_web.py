import json
import sys
import webbrowser
import traceback
import joblib
import pandas as pd

from pathlib import Path
from functools import lru_cache
from http.server import HTTPServer, BaseHTTPRequestHandler


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

sys.path.insert(0, str(ROOT / "src"))

from sms_prediction import predict_sms
from job_features import create_job_features
from job_features import WARNING_PATTERNS


# ==========================================
# 2. LOAD TRAINED JOB MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_job_model():

    model = joblib.load(
        MODEL_DIR / "job_tuned_model.pkl"
    )

    config = joblib.load(
        MODEL_DIR / "job_feature_config.pkl"
    )

    threshold = joblib.load(
        MODEL_DIR / "job_threshold.pkl"
    )

    return model, config, threshold


# ==========================================
# 3. SMS PREDICTION FUNCTION
# ==========================================

def analyze_sms(message):

    result = predict_sms(message)

    return {
        "prediction": result["prediction"],

        "risk": result["risk_level"],

        "score": result["spam_probability"],

        "warnings": result["warnings"],

        "type": "sms"
    }


# ==========================================
# 4. JOB PREDICTION FUNCTION
# ==========================================

def analyze_job(data):

    model, config, settings = load_job_model()

    def binary_value(value):

        return {
            "Yes": 1,
            "No": 0
        }.get(value, float("nan"))

    job_data = {

        "title": data.get("title", ""),

        "company_profile": data.get(
            "company_profile", ""
        ),

        "description": data.get(
            "description", ""
        ),

        "requirements": data.get(
            "requirements", ""
        ),

        "benefits": data.get(
            "benefits", ""
        ),

        "salary_range": data.get(
            "salary_range", "Unknown"
        ),

        "employment_type": data.get(
            "employment_type", "Unknown"
        ),

        "required_experience": data.get(
            "required_experience", "Unknown"
        ),

        "required_education": data.get(
            "required_education", "Unknown"
        ),

        "industry": data.get(
            "industry", "Unknown"
        ),

        "function": data.get(
            "function", "Unknown"
        ),

        "telecommuting": binary_value(
            data.get("telecommuting")
        ),

        "has_company_logo": binary_value(
            data.get("has_company_logo")
        ),

        "has_questions": binary_value(
            data.get("has_questions")
        )
    }

    df = pd.DataFrame([job_data])

    # Apply existing feature engineering
    features = create_job_features(df)

    # Select same features used during training
    X = features[
        config["feature_columns"]
    ].copy()

    for column in config["numeric_features"]:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    for column in config["categorical_features"]:

        X[column] = (
            X[column]
            .fillna("Unknown")
            .replace("", "Unknown")
            .astype(str)
        )

    # Generate SVM decision score
    score = float(
        model.decision_function(X)[0]
    )

    threshold = float(
        settings["threshold"]
    )

    # Apply optimized threshold
    if settings["use_default"]:

        fraud = score > threshold

    else:

        fraud = score >= threshold

    # Extract warning indicators
    warnings = []

    warning_names = {

        "easy_money":
            "Easy money or guaranteed income mentioned",

        "upfront_payment":
            "Upfront payment or registration fee mentioned",

        "no_experience":
            "No experience or qualification requirement",

        "urgency":
            "Urgency or pressure language",

        "personal_information":
            "Sensitive personal information mentioned",

        "remote_work":
            "Remote working arrangement mentioned",

        "external_contact":
            "External communication platform mentioned"
    }

    for feature in WARNING_PATTERNS:

        if features.loc[0, feature] == 1:

            warnings.append(
                warning_names.get(
                    feature,
                    feature.replace("_", " ").title()
                )
            )

    # Supplementary rule-based caution
    payment_flag = bool(
        features.loc[0, "upfront_payment"]
    )

    if fraud:

        prediction = "Potentially Fraudulent Job"
        risk = "High"

    elif payment_flag or len(warnings) >= 3:

        prediction = "Review This Job Carefully"
        risk = "Medium"

    else:

        prediction = "Job Model Did Not Flag Fraud"
        risk = "Low"

    return {

        "prediction": prediction,

        "risk": risk,

        "score": round(score, 4),

        "threshold": round(threshold, 4),

        "model_flag": bool(fraud),

        "warnings": warnings,

        "type": "job"
    }


# ==========================================
# 5. WEBSITE HTML, CSS AND JAVASCRIPT
# ==========================================

HTML = r"""

<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>ScamShield AI | Digital Safety</title>

<style>

/* GENERAL STYLING */

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: "Segoe UI", Arial, sans-serif;
    background:
        radial-gradient(
            ellipse at 78% 15%,
            #dcd6ff,
            transparent 45%
        ),
        linear-gradient(
            135deg,
            #edf5ff,
            #f6f5ff,
            #eef2ff
        );

    color: #172047;
    min-height: 100vh;
}

button, input, textarea, select {
    font-family: inherit;
}

button {
    cursor: pointer;
    transition: all 0.25s ease;
}

button:hover {
    transform: translateY(-2px);
}

/* NAVIGATION BAR */

.navbar {
    background: rgba(255,255,255,0.85);
    backdrop-filter: blur(18px);
    border-bottom: 1px solid #e3e6f7;
    position: sticky;
    top: 0;
    z-index: 100;
}

.nav-content {
    max-width: 1100px;
    margin: auto;
    min-height: 78px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0 24px;
}

.logo {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -1px;
}

.logo span {
    color: #6246ea;
}

.logo-icon {
    width: 40px;
    height: 44px;
}

.nav-links {
    display: flex;
    gap: 24px;
}

.nav-links button {
    background: transparent;
    border: none;
    color: #4b5578;
    font-size: 15px;
    font-weight: 600;
}

.nav-links button:hover {
    color: #6246ea;
}

/* MAIN CONTAINER */

.container {
    width: 92%;
    max-width: 1000px;
    margin: auto;
}

/* HERO SECTION */

.hero {
    display: flex;
    justify-content: space-between;
    align-items: center;
    min-height: 285px;
    padding: 20px;
}

.hero-text {
    max-width: 570px;
}

.badge {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    font-size: 12px;
    letter-spacing: 1.8px;
    font-weight: 700;
    color: #5b46d8;
    text-transform: uppercase;
}

.status-dot {
    height: 9px;
    width: 9px;
    background: #17b978;
    border-radius: 50%;
    box-shadow: 0 0 0 5px #d4f4e7;
    animation: pulse 2s infinite;
}

@keyframes pulse {

    50% {
        opacity: 0.5;
    }
}

.hero h1 {
    font-size: clamp(44px, 5vw, 70px);
    font-weight: 800;
    letter-spacing: -3px;
    line-height: 1.1;
    margin: 15px 0;
}

.gradient-text {
    background: linear-gradient(
        100deg,
        #345cf4,
        #8139e9
    );

    background-clip: text;
    -webkit-background-clip: text;
    color: transparent;
}

.hero p {
    font-size: 19px;
    color: #596584;
    line-height: 1.6;
    max-width: 480px;
}

/* ANIMATED SHIELD */

.shield-area {
    width: 330px;
    max-width: 40%;
}

.shield-area svg {
    width: 100%;
    overflow: visible;
}

.floating {
    animation: floating 4s ease-in-out infinite;
}

@keyframes floating {

    0%, 100% {
        transform: translateY(0);
    }

    50% {
        transform: translateY(-10px);
    }
}

/* SCANNER CARD */

.scanner-card {
    background: white;
    border-radius: 26px;
    padding: 32px;
    border: 1px solid #e2e5fa;

    box-shadow:
        0 20px 60px rgba(66, 64, 150, 0.11);

    animation: fadeIn 0.5s ease;
}

@keyframes fadeIn {

    from {
        opacity: 0;
        transform: translateY(12px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* SCANNER TABS */

.tabs {
    display: flex;
    background: #f1f3fb;
    padding: 6px;
    border-radius: 16px;
    margin-bottom: 25px;
    gap: 5px;
}

.tab {
    flex: 1;
    padding: 15px;
    border: none;
    background: transparent;
    border-radius: 12px;
    font-size: 16px;
    font-weight: 600;
    color: #68718f;
}

.tab.active {
    color: #5942e9;
    background: white;

    box-shadow:
        0 3px 12px rgba(44, 47, 100, 0.12);
}

.tab svg {
    vertical-align: middle;
    margin-right: 7px;
}

/* INPUTS */

label {
    display: block;
    font-size: 15px;
    font-weight: 600;
    margin-bottom: 8px;
}

textarea, input, select {

    display: block;
    width: 100%;
    border: 1.5px solid #d9deee;
    border-radius: 13px;
    background: #fcfcff;
    color: #172047;
    font-size: 15px;
    padding: 14px;
    outline: none;
    transition: 0.25s;
}

textarea {
    min-height: 150px;
    resize: vertical;
    line-height: 1.7;
}

textarea:focus,
input:focus,
select:focus {
    border-color: #7357ed;
    box-shadow: 0 0 0 4px #f0edff;
    background: white;
}

textarea::placeholder,
input::placeholder {
    color: #8b94b0;
}

.input-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.clear-btn {
    background: transparent;
    border: none;
    color: #694be3;
    font-weight: 600;
    font-size: 14px;
}

.input-footer {
    display: flex;
    justify-content: space-between;
    gap: 15px;
    margin-top: 9px;
    color: #747e9b;
    font-size: 13px;
}

/* EXAMPLES */

.examples {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    align-items: center;
    margin: 22px 0;
}

.examples span {
    font-size: 13px;
    color: #697491;
}

.example-btn {
    border: none;
    background: #f0efff;
    color: #5945c8;
    border-radius: 30px;
    font-size: 13px;
    font-weight: 500;
    padding: 9px 15px;
}

.example-btn:hover {
    background: #ded9ff;
}

/* JOB FIELDS */

.field-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    margin-top: 20px;
}

.field {
    margin-bottom: 18px;
}

details {
    margin: 20px 0;
    background: #f8f9ff;
    border-radius: 14px;
    padding: 18px;
}

summary {
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
    color: #5742d7;
}

/* SCAN BUTTON */

.action-row {
    border-top: 1px solid #e9ecf6;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 23px;
    gap: 15px;
}

.privacy {
    color: #74809c;
    font-size: 13px;
}

.scan-btn {
    background: linear-gradient(
        115deg,
        #365bf1,
        #783aea
    );

    color: white;
    border: none;
    border-radius: 14px;
    padding: 17px 34px;
    font-size: 16px;
    font-weight: 600;

    box-shadow:
        0 7px 18px rgba(92, 64, 220, 0.25);
}

.scan-btn:hover {
    box-shadow:
        0 10px 24px rgba(92, 64, 220, 0.35);
}

.scan-btn:disabled {
    opacity: 0.65;
    cursor: wait;
}

/* RESULT CARD */

.result {
    display: none;
    margin-top: 25px;
    border-radius: 18px;
    padding: 26px;
    animation: fadeIn 0.4s ease;
}

.high {
    background: #fff1f2;
    border: 1px solid #fecdd3;
    color: #b91c1c;
}

.medium {
    background: #fffbeb;
    border: 1px solid #fde68a;
    color: #a16207;
}

.low {
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
    color: #047857;
}

.result h2 {
    font-size: 25px;
    margin-bottom: 10px;
}

.result p {
    margin: 10px 0;
    line-height: 1.6;
}

.result ul {
    margin: 12px 0 15px 22px;
    line-height: 1.8;
}

.risk-track {
    height: 10px;
    background: rgba(0,0,0,0.08);
    border-radius: 20px;
    margin: 15px 0;
    overflow: hidden;
}

.risk-fill {
    height: 100%;
    width: 0;
    background: currentColor;
    border-radius: 20px;
    transition: width 0.8s ease;
}

/* LOADING ANIMATION */

.loading {
    display: none;
    text-align: center;
    padding: 25px;
    color: #6246ea;
    font-weight: 600;
}

.spinner {
    width: 38px;
    height: 38px;
    margin: 0 auto 15px;
    border: 4px solid #e5e0ff;
    border-top-color: #6246ea;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
}

@keyframes spin {

    to {
        transform: rotate(360deg);
    }
}

/* PERFORMANCE DASHBOARD */

dialog {
    border: none;
    border-radius: 24px;
    padding: 28px;
    width: min(92%, 650px);
    max-height: 85vh;
    margin: auto;
    color: #172047;
}

dialog::backdrop {
    background: rgba(15, 23, 60, 0.55);
    backdrop-filter: blur(6px);
}

.dialog-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 20px;
}

.close-btn {
    border: none;
    background: #f0efff;
    border-radius: 50%;
    width: 35px;
    height: 35px;
    font-size: 20px;
}

.metric {
    margin: 17px 0;
}

.metric-label {
    display: flex;
    justify-content: space-between;
    margin-bottom: 7px;
    font-size: 14px;
}

.metric-track {
    height: 11px;
    background: #edf0f8;
    border-radius: 10px;
    overflow: hidden;
}

.metric-fill {
    height: 100%;
    border-radius: 10px;

    background: linear-gradient(
        90deg,
        #365bf1,
        #8139e9
    );
}

.model-title {
    margin: 25px 0 15px;
    font-size: 18px;
}

.info-text {
    color: #626e8e;
    font-size: 15px;
    line-height: 1.8;
}

/* FOOTER */

footer {
    padding: 28px 10px 40px;
    display: flex;
    justify-content: space-between;
    gap: 15px;
    color: #747e9b;
    font-size: 13px;
}

/* RESPONSIVE WEBSITE */

@media(max-width: 720px) {

    .nav-content {
        padding: 0 12px;
        min-height: 65px;
    }

    .logo {
        font-size: 18px;
        gap: 5px;
    }

    .logo-icon {
        width: 28px;
    }

    .nav-links {
        gap: 10px;
    }

    .nav-links button {
        font-size: 12px;
    }

    .hero {
        min-height: 220px;
        padding: 10px 3px;
    }

    .hero h1 {
        font-size: 40px;
        letter-spacing: -2px;
    }

    .hero p {
        font-size: 15px;
    }

    .shield-area {
        max-width: 30%;
    }

    .badge {
        font-size: 9px;
    }

    .scanner-card {
        padding: 18px;
    }

    .field-grid {
        grid-template-columns: 1fr;
    }

    .action-row {
        flex-direction: column-reverse;
    }

    .scan-btn {
        width: 100%;
    }

    .tab {
        font-size: 14px;
        padding: 12px 5px;
    }

    footer {
        flex-direction: column;
        text-align: center;
    }

}

@media(prefers-reduced-motion: reduce) {

    * {
        animation: none !important;
        transition: none !important;
    }
}

</style>

</head>

<body>

<!-- NAVIGATION BAR -->

<header class="navbar">

    <div class="nav-content">

        <div class="logo">

            <svg class="logo-icon"
                 viewBox="0 0 36 40">

                <path
                    fill="#5544ed"
                    d="M18 1 Q26 6 34 7
                       V19 Q33 31 18 39
                       Q3 31 2 19 V7 Q10 6 18 1"/>

                <path
                    d="M10 19 L16 25 L27 12"
                    fill="none"
                    stroke="white"
                    stroke-width="3.5"
                    stroke-linecap="round"
                    stroke-linejoin="round"/>

            </svg>

            <div>ScamShield <span>AI</span></div>

        </div>

        <div class="nav-links">

            <button onclick="showHow()">
                How it works
            </button>

            <button onclick="showResults()">
                Model results
            </button>

        </div>

    </div>

</header>


<main class="container">

    <!-- HERO SECTION -->

    <section class="hero">

        <div class="hero-text">

            <div class="badge">

                <div class="status-dot"></div>

                AI-POWERED SCAM DETECTION

            </div>

            <h1>

                Is it a
                <span class="gradient-text">
                    scam?
                </span>

            </h1>

            <p>

                Check suspicious messages and job
                offers before you reply.
                Make smarter decisions with AI.

            </p>

        </div>


        <!-- ANIMATED SHIELD -->

        <div class="shield-area">

            <svg viewBox="0 0 380 260">

                <defs>

                    <linearGradient id="shieldGradient"
                        x1="0" y1="0" x2="1" y2="1">

                        <stop offset="0%"
                            stop-color="#91d7ff"/>

                        <stop offset="50%"
                            stop-color="#6554ff"/>

                        <stop offset="100%"
                            stop-color="#4322bf"/>

                    </linearGradient>

                    <linearGradient id="outerGradient">

                        <stop offset="0%"
                            stop-color="#a5efff"/>

                        <stop offset="100%"
                            stop-color="#9e78ff"/>

                    </linearGradient>

                </defs>

                <ellipse
                    cx="190"
                    cy="229"
                    rx="81"
                    ry="9"
                    fill="#8668e9"
                    opacity="0.22"/>

                <ellipse
                    cx="190"
                    cy="125"
                    rx="177"
                    ry="70"
                    transform="rotate(-18 190 125)"
                    stroke="white"
                    stroke-width="2"
                    fill="none"/>

                <ellipse
                    cx="190"
                    cy="125"
                    rx="155"
                    ry="100"
                    stroke="white"
                    stroke-dasharray="5 6"
                    fill="none"/>

                <g class="floating">

                    <path
                        d="M190 25
                           Q230 48 270 55
                           V125
                           Q267 182 190 220
                           Q113 182 110 125
                           V55
                           Q150 48 190 25Z"
                        fill="url(#outerGradient)"
                        stroke="white"
                        stroke-width="3"/>

                    <path
                        d="M190 40
                           Q225 60 256 66
                           V123
                           Q252 172 190 203
                           Q128 172 124 123
                           V66
                           Q155 60 190 40Z"
                        fill="url(#shieldGradient)"/>

                    <path
                        d="M190 40
                           V203
                           Q128 172 124 123
                           V66
                           Q155 60 190 40Z"
                        fill="white"
                        opacity="0.12"/>

                    <path
                        d="M155 118 L180 143 L226 90"
                        fill="none"
                        stroke="white"
                        stroke-width="15"
                        stroke-linecap="round"
                        stroke-linejoin="round"/>

                </g>

                <g transform="translate(40 60) rotate(-12)">

                    <rect width="65"
                        height="60"
                        rx="17"
                        fill="white"/>

                    <rect x="15" y="17"
                        width="35" height="25"
                        rx="4"
                        fill="#e4e2ff"
                        stroke="#6246ea"
                        stroke-width="3"/>

                    <path
                        d="M16 19 L32 31 L49 19"
                        stroke="#6246ea"
                        stroke-width="3"
                        fill="none"/>

                </g>

                <g transform="translate(276 140) rotate(12)">

                    <rect width="68"
                        height="62"
                        rx="18"
                        fill="white"/>

                    <rect x="16" y="22"
                        width="36" height="24"
                        rx="4"
                        fill="#dedaff"
                        stroke="#6246ea"
                        stroke-width="3"/>

                    <path
                        d="M27 22 V16 H41 V22
                           M16 32 H52 M34 31 V37"
                        stroke="#6246ea"
                        stroke-width="3"
                        fill="none"/>

                </g>

                <circle cx="309"
                    cy="60"
                    r="7"
                    fill="#8d69ff"/>

                <circle cx="70"
                    cy="185"
                    r="5"
                    fill="#6755eb"/>

            </svg>

        </div>

    </section>


    <!-- SCANNER CARD -->

    <section class="scanner-card">

        <div class="tabs">

            <button
                class="tab active"
                id="smsTab"
                onclick="switchTab('sms')">

                <svg width="20" height="20"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                    stroke-width="2"
                    fill="none">

                    <path d="M5 3H19Q22 3 22 6
                             V16Q22 19 19 19
                             H9L3 22V6Q3 3 5 3Z"/>

                    <path d="M7 9H18 M7 13H14"/>

                </svg>

                Message Scanner

            </button>

            <button
                class="tab"
                id="jobTab"
                onclick="switchTab('job')">

                <svg width="20" height="20"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                    stroke-width="2"
                    fill="none">

                    <rect x="2" y="7"
                        width="20" height="14"
                        rx="3"/>

                    <path d="M8 7V3H16V7
                             M2 13H22 M12 12V4"/>

                </svg>

                Job Scanner

            </button>

        </div>


        <form id="scannerForm">

            <!-- JOB TITLE -->

            <div id="jobTitleSection"
                 class="field"
                 style="display:none">

                <label for="title">
                    Job Title
                </label>

                <input
                    id="title"
                    name="title"
                    placeholder="e.g. Junior Software Engineer"
                    maxlength="250">

            </div>


            <!-- MAIN TEXT INPUT -->

            <div class="input-header">

                <label id="mainLabel" for="message">

                    Message to check

                </label>

                <button
                    type="button"
                    class="clear-btn"
                    onclick="clearForm()">

                    Clear

                </button>

            </div>

            <textarea
                id="message"
                name="description"
                maxlength="3000"
                placeholder="Paste your suspicious message here..."
                required></textarea>

            <div class="input-footer">

                <span>
                    Remove personal details, passwords and OTPs.
                </span>

                <span id="counter">
                    0 / 3000
                </span>

            </div>


            <!-- ADDITIONAL JOB FEATURES -->

            <details
                id="jobDetails"
                style="display:none">

                <summary>

                    Additional job details (optional)

                </summary>

                <div class="field-grid">

                    <div>

                        <label>Company Profile</label>

                        <input
                            name="company_profile"
                            placeholder="Company information">

                    </div>

                    <div>

                        <label>Requirements</label>

                        <input
                            name="requirements"
                            placeholder="Skills and qualifications">

                    </div>

                    <div>

                        <label>Benefits</label>

                        <input
                            name="benefits"
                            placeholder="Benefits and allowances">

                    </div>

                    <div>

                        <label>Employment Type</label>

                        <select name="employment_type">

                            <option>Unknown</option>
                            <option>Full-time</option>
                            <option>Part-time</option>
                            <option>Contract</option>
                            <option>Temporary</option>
                            <option>Other</option>

                        </select>

                    </div>

                    <div>

                        <label>Required Experience</label>

                        <select name="required_experience">

                            <option>Unknown</option>
                            <option>Internship</option>
                            <option>Entry level</option>
                            <option>Associate</option>
                            <option>Mid-Senior level</option>
                            <option>Director</option>
                            <option>Executive</option>
                            <option>Not Applicable</option>

                        </select>

                    </div>

                    <div>

                        <label>Required Education</label>

                        <select name="required_education">

                            <option>Unknown</option>
                            <option>Bachelor's Degree</option>
                            <option>Master's Degree</option>
                            <option>High School or equivalent</option>
                            <option>Doctorate</option>
                            <option>Unspecified</option>

                        </select>

                    </div>

                    <div>

                        <label>Industry</label>

                        <input
                            name="industry"
                            placeholder="e.g. Computer Software">

                    </div>

                    <div>

                        <label>Job Function</label>

                        <input
                            name="function"
                            placeholder="e.g. Engineering">

                    </div>

                    <div>

                        <label>Remote Work</label>

                        <select name="telecommuting">

                            <option>Unknown</option>
                            <option>Yes</option>
                            <option>No</option>

                        </select>

                    </div>

                    <div>

                        <label>Company Logo Available</label>

                        <select name="has_company_logo">

                            <option>Unknown</option>
                            <option>Yes</option>
                            <option>No</option>

                        </select>

                    </div>

                    <div>

                        <label>Screening Questions</label>

                        <select name="has_questions">

                            <option>Unknown</option>
                            <option>Yes</option>
                            <option>No</option>

                        </select>

                    </div>

                </div>

            </details>


            <!-- EXAMPLE BUTTONS -->

            <div class="examples" id="examples">

            </div>


            <!-- SCAN BUTTON -->

            <div class="action-row">

                <div class="privacy">

                    Processed locally on your computer.

                </div>

                <button
                    type="submit"
                    class="scan-btn"
                    id="scanButton">

                    Scan Message →

                </button>

            </div>

        </form>


        <!-- LOADING ANIMATION -->

        <div class="loading" id="loading">

            <div class="spinner"></div>

            Analyzing with ScamShield AI...

        </div>


        <!-- RESULT DISPLAY -->

        <div class="result"
             id="result"
             aria-live="polite">

        </div>

    </section>


    <!-- FOOTER -->

    <footer>

        <span>
            ScamShield AI · Machine Learning Project
        </span>

        <span>
            Predictions are advisory. Always verify independently.
        </span>

    </footer>

</main>


<!-- MODEL PERFORMANCE POPUP -->

<dialog id="popup">

    <div class="dialog-header">

        <h2 id="popupTitle"></h2>

        <button class="close-btn"
                onclick="document.getElementById('popup').close()">

            ×

        </button>

    </div>

    <div id="popupContent"></div>

</dialog>


<script>

// =========================================
// JAVASCRIPT CONFIGURATION
// =========================================

let currentMode = "sms";
let revision = 0;

const form = document.getElementById("scannerForm");

const message = document.getElementById("message");

const result = document.getElementById("result");

const loading = document.getElementById("loading");

const scanButton = document.getElementById("scanButton");


// =========================================
// EXAMPLE MESSAGES
// =========================================

const smsExamples = {

    "Prize scam":
        "Congratulations! You have won a free prize. Claim your reward now. Act now!",

    "Bank alert":
        "Your account has been suspended. Verify your account immediately and share your OTP.",

    "Normal message":
        "Hey Maryam, are you coming to university tomorrow?",

    "Easy money":
        "Earn money from home. No experience required. Register today."
};

const jobExamples = {

    "Registration fee":
        "Earn money from home. No experience required. Pay a registration fee to start immediately.",

    "Suspicious hiring":
        "Guaranteed income. No skills required. Apply immediately and contact directly via WhatsApp.",

    "Software job":
        "We are hiring a junior software engineer with knowledge of Python, SQL and Git. Candidates will participate in a technical interview and work with our engineering team.",

    "Remote job":
        "Work from home with flexible working hours. Applicants should have two years of customer support experience."
};


// =========================================
// SWITCH BETWEEN MODULES
// =========================================

function switchTab(mode) {

    currentMode = mode;

    clearForm();

    const isJob = mode === "job";

    document.getElementById("smsTab")
        .classList.toggle("active", !isJob);

    document.getElementById("jobTab")
        .classList.toggle("active", isJob);

    document.getElementById("jobTitleSection")
        .style.display = isJob ? "block" : "none";

    document.getElementById("jobDetails")
        .style.display = isJob ? "block" : "none";

    document.getElementById("mainLabel")
        .textContent = isJob
        ? "Job Description"
        : "Message to check";

    message.placeholder = isJob
        ? "Paste the job advertisement here..."
        : "Paste your suspicious message here...";

    message.maxLength = isJob ? 20000 : 3000;

    scanButton.textContent = isJob
        ? "Scan Job Offer →"
        : "Scan Message →";

    updateCounter();

    generateExamples();
}


// =========================================
// GENERATE EXAMPLE BUTTONS
// =========================================

function generateExamples() {

    const container =
        document.getElementById("examples");

    container.replaceChildren();

    const text = document.createElement("span");

    text.textContent = "Try an example";

    container.appendChild(text);

    const examples = currentMode === "sms"
        ? smsExamples
        : jobExamples;

    for (const [name, value] of Object.entries(examples)) {

        const button = document.createElement("button");

        button.type = "button";

        button.className = "example-btn";

        button.textContent = name;

        button.onclick = function() {

            clearForm();

            message.value = value;

            updateCounter();

            message.focus();
        };

        container.appendChild(button);
    }

}


// =========================================
// CHARACTER COUNTER
// =========================================

function updateCounter() {

    document.getElementById("counter")
        .textContent =
        message.value.length + " / " + message.maxLength;
}

form.addEventListener("input", function() {

    revision++;

    updateCounter();

    result.style.display = "none";

});


// =========================================
// CLEAR FORM
// =========================================

function clearForm() {

    revision++;

    form.reset();

    result.style.display = "none";

    document.getElementById("jobDetails").open = false;

    updateCounter();
}


// =========================================
// SEND DATA TO PYTHON MODEL
// =========================================

form.addEventListener("submit", async function(event) {

    event.preventDefault();

    if (!message.value.trim()) {

        alert("Please enter some text first.");

        return;
    }

    const requestRevision = ++revision;

    const data = Object.fromEntries(
        new FormData(form)
    );

    data.mode = currentMode;

    loading.style.display = "block";

    result.style.display = "none";

    scanButton.disabled = true;

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(data)

        });

        if (!response.ok) {

            throw new Error("Prediction failed.");
        }

        const prediction = await response.json();

        if (requestRevision === revision) {

            displayResult(prediction);
        }

    }

    catch (error) {

        if (requestRevision === revision) {

            result.className = "result medium";

            result.style.display = "block";

            result.textContent =
                "Unable to analyze. Please check the Python terminal.";

        }
    }

    finally {

        loading.style.display = "none";

        scanButton.disabled = false;

    }

});


// =========================================
// DISPLAY PREDICTION RESULTS
// =========================================

function displayResult(data) {

    result.replaceChildren();

    result.className =
        "result " + data.risk.toLowerCase();

    result.style.display = "block";

    function addText(tag, text) {

        const element = document.createElement(tag);

        element.textContent = text;

        result.appendChild(element);

        return element;
    }

    addText("h2", data.prediction);

    addText("strong", "Risk Level: " + data.risk);

    if (data.type === "sms") {

        addText(
            "p",
            "ML Spam Score: " + data.score + "%"
        );

        const track = document.createElement("div");

        track.className = "risk-track";

        const fill = document.createElement("div");

        fill.className = "risk-fill";

        track.appendChild(fill);

        result.appendChild(track);

        requestAnimationFrame(function() {

            fill.style.width =
                Math.max(0, Math.min(100, data.score)) + "%";

        });

    }

    else {

        addText(
            "p",
            "SVM Decision Score: " + data.score
        );

        addText(
            "p",
            "Optimized Threshold: " + data.threshold
        );

        addText(
            "p",
            data.model_flag
            ? "The trained model flagged this advertisement."
            : "The trained model did not flag this advertisement."
        );

        addText(
            "p",
            "Providing complete job details can improve the quality of the assessment."
        );
    }

    if (data.warnings.length > 0) {

        addText(
            "h3",
            "Indicators to review"
        );

        const list = document.createElement("ul");

        data.warnings.forEach(function(warning) {

            const item = document.createElement("li");

            item.textContent = warning;

            list.appendChild(item);

        });

        result.appendChild(list);

        addText(
            "p",
            "These indicators come from phrase checks. Individual indicators do not establish fraud."
        );

    }

    else {

        addText(
            "p",
            "No predefined warning indicators found."
        );

    }

    addText("h3", "Safety Recommendation");

    if (data.risk === "High") {

        addText(
            "p",
            "Avoid sending money or sharing sensitive information. Verify the sender or employer independently."
        );

    }

    else if (data.risk === "Medium") {

        addText(
            "p",
            "Proceed carefully. Verify the information through an official source before responding."
        );

    }

    else {

        addText(
            "p",
            "Remain cautious. A low-risk result cannot guarantee that the content is safe."
        );

    }

    result.scrollIntoView({

        behavior: "smooth",
        block: "nearest"

    });

}


// =========================================
// MODEL PERFORMANCE DASHBOARD
// =========================================

function showResults() {

    document.getElementById("popupTitle")
        .textContent = "Model Performance";

    const models = [

        {
            name: "SMS Spam Detection",

            metrics: {
                "Accuracy": 98.16,
                "Precision": 91.60,
                "Recall": 93.75,
                "F1 Score": 92.66
            }
        },

        {
            name: "Fake Job Detection",

            metrics: {
                "Accuracy": 98.55,
                "Precision": 88.19,
                "Recall": 78.32,
                "F1 Score": 82.96,
                "ROC-AUC": 98.56
            }
        }
    ];

    let content = `

        <p class="info-text">

            Performance on held-out testing datasets.
            Additional rule-based warnings are excluded
            from these model metrics.

        </p>

    `;

    models.forEach(function(model) {

        content += `

            <h3 class="model-title">

                ${model.name}

            </h3>

        `;

        for (const [name, value] of
            Object.entries(model.metrics)) {

            content += `

                <div class="metric">

                    <div class="metric-label">

                        <span>${name}</span>

                        <strong>${value.toFixed(2)}%</strong>

                    </div>

                    <div class="metric-track">

                        <div class="metric-fill"
                            style="width:${value}%">
                        </div>

                    </div>

                </div>

            `;

        }

    });

    document.getElementById("popupContent")
        .innerHTML = content;

    document.getElementById("popup")
        .showModal();

}


// =========================================
// HOW IT WORKS POPUP
// =========================================

function showHow() {

    document.getElementById("popupTitle")
        .textContent = "How ScamShield AI Works";

    document.getElementById("popupContent")
        .innerHTML = `

        <div class="info-text">

            <h3>1. Choose a scanner</h3>

            <p>
                Select either message detection
                or fake job advertisement detection.
            </p>

            <br>

            <h3>2. Enter suspicious content</h3>

            <p>
                Paste a message or job advertisement.
                Provide additional job details when available.
            </p>

            <br>

            <h3>3. Machine learning analysis</h3>

            <p>
                The message scanner uses a trained text
                classification pipeline and phrase rules.
                The job scanner uses word and character
                TF-IDF, numerical features, categorical
                encoding and an optimized Linear SVM.
            </p>

            <br>

            <h3>4. Review the results</h3>

            <p>
                Review the prediction, risk level,
                warning indicators and recommendations.
            </p>

            <br>

            <h3>5. Understand the limitations</h3>

            <p>
                The models can make mistakes.
                Always verify important messages
                and employment offers independently.
            </p>

        </div>

    `;

    document.getElementById("popup")
        .showModal();

}


// Initialize website
switchTab("sms");

</script>

</body>

</html>

"""


# ==========================================
# 6. PYTHON WEB SERVER
# ==========================================

class ScamShieldHandler(BaseHTTPRequestHandler):

    def send_data(
        self,
        content,
        content_type,
        status=200
    ):

        self.send_response(status)

        self.send_header(
            "Content-Type",
            content_type + "; charset=utf-8"
        )

        self.send_header(
            "Content-Length",
            str(len(content))
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.end_headers()

        self.wfile.write(content)


    def do_GET(self):

        if self.headers.get("Host") != HOST:
            self.send_error(403)
            return

        if self.path == "/":

            self.send_data(
                HTML.encode("utf-8"),
                "text/html"
            )

        else:

            self.send_error(404)


    def do_POST(self):

        if self.path != "/predict":

            self.send_error(404)
            return

        if (
            self.headers.get("Host") != HOST
            or self.headers.get("Origin") != URL
            or self.headers.get_content_type()
            != "application/json"
        ):

            self.send_error(403)
            return

        try:

            length = int(
                self.headers.get("Content-Length", 0)
            )

            if length <= 0 or length > 250000:

                self.send_error(413)
                return

            body = self.rfile.read(length)

            data = json.loads(
                body.decode("utf-8")
            )

            message = data.get(
                "description", ""
            ).strip()

            if not message:

                self.send_error(400)
                return

            if data.get("mode") == "sms":

                result = analyze_sms(message)

            elif data.get("mode") == "job":

                result = analyze_job(data)

            else:

                self.send_error(400)
                return

            response = json.dumps(
                result
            ).encode("utf-8")

            self.send_data(
                response,
                "application/json"
            )

        except Exception:

            traceback.print_exc()

            self.send_data(
                b'{"error":"Prediction failed"}',
                "application/json",
                500
            )


# ==========================================
# 7. START WEBSITE
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print("SCAMSHIELD AI - WEB APPLICATION")

    print("=" * 60)

    print("\nLoading trained machine learning models...")

    load_job_model()

    print("Machine learning models loaded successfully!")

    server = HTTPServer(
        ("127.0.0.1", 0),
        ScamShieldHandler
    )

    HOST = f"127.0.0.1:{server.server_port}"

    URL = f"http://{HOST}"

    print("\nWebsite running successfully!")

    print("\nOpen this URL:")

    print(URL)

    print("\nPress CTRL + C to stop the website.")

    webbrowser.open(URL)

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nScamShield AI stopped.")

    finally:

        server.server_close()