<div align="center">

# 🛡️ ScamShield AI

<p align="center">
  <a href="https://scamshield-ai-uet.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Launch_Live_Demo-ScamShield_AI-6C3CE9?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch ScamShield AI">
  </a>
</p>

<p align="center">
  <b>Detect suspicious messages and fraudulent job advertisements using AI.</b>
</p>

<p align="center">
  <a href="https://scamshield-ai-uet.streamlit.app/">🌐 Live Website</a>
  •
  <a href="https://github.com/Maryamarsha/ScamShield-AI">💻 GitHub Repository</a>
</p>

---

### Intelligent Multi-Category Online Scam Detection System

**Detect • Analyze • Protect**

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit_Learn-orange)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-purple)
![Frontend](https://img.shields.io/badge/Frontend-HTML_CSS_JS-green)
![Status](https://img.shields.io/badge/Status-Local_App_Ready-success)

An intelligent machine learning-based web application for identifying suspicious SMS messages and fraudulent job advertisements.

</div>

---

## 📌 Project Overview

ScamShield AI is a machine learning project designed to help
users identify potentially fraudulent digital content.

The system combines natural language processing, supervised
machine learning, feature engineering and rule-based warning
indicators to provide interactive risk assessments.

The application currently supports two detection modules.

- SMS Spam and Suspicious Message Detection
- Fake Job Advertisement Detection

The system also provides warning indicators and safety
recommendations to help users make informed decisions.

---

## 🎯 Project Objectives

- Detect potentially fraudulent online content.
- Develop reusable end-to-end machine learning pipelines.
- Compare multiple classification algorithms.
- Handle imbalanced datasets.
- Optimize model hyperparameters.
- Evaluate models on unseen test data.
- Provide understandable warning indicators.
- Develop an interactive web application.

---

## 🚀 Key Features

### SMS Detection

- Machine learning-based spam classification
- TF-IDF text vectorization
- Hybrid rule-based analysis
- Estimated spam scores
- Suspicious phrase identification
- Risk assessment
- Safety recommendations

### Fake Job Detection

- Fraudulent job advertisement classification
- Word-level and character-level TF-IDF
- Advanced feature engineering
- Numerical and categorical feature processing
- Class imbalance handling
- Optimized Linear SVM
- Decision threshold optimization
- Suspicious language indicators

### Interactive Web Application

- Responsive user interface
- Animated cybersecurity graphics
- Interactive scanner tabs
- Real-time prediction requests
- Example advertisements and messages
- Color-coded risk assessments
- Model performance dashboard

---

## 🏗️ System Architecture

```mermaid
flowchart TD

    A[User Input] --> B[ScamShield AI]

    B --> C[SMS Scanner]
    B --> D[Job Scanner]

    C --> E[TF-IDF Pipeline]
    C --> F[Rule-Based Analysis]

    D --> G[Feature Engineering]
    G --> H[ColumnTransformer]

    E --> I[SMS Classifier]
    H --> J[Optimized Linear SVM]

    I --> K[Risk Assessment]
    F --> K
    J --> K

    K --> L[Prediction Results]
    L --> M[Warning Indicators]
    L --> N[Safety Recommendations]
```

---

## 📊 Datasets

### 1. SMS Spam Collection

Source: UCI Machine Learning Repository

- Original parsed records: 5,572
- Cleaned records: 5,158
- Training records: 4,126
- Testing records: 1,032

Target labels

- 0 — Ham
- 1 — Spam

[Download SMS Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

### 2. Employment Scam Aegean Dataset (EMSCAD)

Source: Real or Fake Job Posting Prediction

- Original records: 17,880
- Training records after cleaning and splitting: 12,697
- Legitimate training advertisements: 12,127
- Fraudulent training advertisements: 570

Target labels

- 0 — Legitimate
- 1 — Fraudulent

[Download Job Dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)

Raw and processed datasets are excluded from this repository.

---

## 🧠 Machine Learning Methodology

### Data Preprocessing

- Missing-value handling
- Duplicate removal
- Conflicting-label removal
- Text normalization
- HTML tag removal
- Binary label encoding
- Stratified train-test splitting

### Feature Engineering

- Word count
- Character count
- Description length
- Company profile length
- URL and email counts
- Digit frequency
- Capitalization ratio
- Missing information indicators
- Suspicious language patterns
- Payment-related indicators

Selected engineered features are combined with text and
categorical inputs during model training.

### Machine Learning Algorithms

| Algorithm | Application |
|---|---|
| Logistic Regression | SMS and Job Detection |
| Multinomial Naive Bayes | SMS Detection |
| Random Forest | SMS and Job Detection |
| Linear Support Vector Machine | Job Detection |

### Optimization Techniques

- Scikit-learn Pipeline
- ColumnTransformer
- TF-IDF Vectorization
- One-Hot Encoding
- Standard Scaling
- Class Weighting
- Stratified 5-Fold Cross-Validation
- GridSearchCV
- Decision Threshold Optimization

---

## 📈 Final Model Performance

The following results were obtained using held-out testing
datasets.

| Evaluation Metric | SMS Detection | Fake Job Detection |
|---|---:|---:|
| Accuracy | 98.16% | 98.55% |
| Precision | 91.60% | 88.19% |
| Recall | 93.75% | 78.32% |
| F1-Score | 92.66% | 82.96% |
| ROC-AUC | See evaluation report | 98.56% |

Precision, recall and F1-score refer to the positive class.

The reported metrics evaluate the trained classifiers.
Supplementary rule-based warnings have not been independently
evaluated as a combined classification system.

---

## 📉 Model Evaluation Visualizations

### SMS Detection — Confusion Matrix

![SMS Confusion Matrix](reports/sms_confusion_matrix.png)

### SMS Detection — ROC Curve

![SMS ROC Curve](reports/sms_roc_curve.png)

### Fake Job Detection — Confusion Matrix

![Job Confusion Matrix](reports/job_confusion_matrix.png)

### Fake Job Detection — ROC Curve

![Job ROC Curve](reports/job_roc_curve.png)

### Precision-Recall Curve

![Precision Recall Curve](reports/job_precision_recall_curve.png)

### Threshold Optimization

![Threshold Optimization](reports/job_threshold_optimization.png)

### Final Job Detection Performance

![Job Performance](reports/job_final_performance.png)

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Joblib | Model serialization |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| HTML5 | Website structure |
| CSS3 | Styling and animations |
| JavaScript | Interactive functionality |
| Git and GitHub | Version control |

---

## 📂 Project Structure

```text
ScamShield-AI/
│
├── models/
│   ├── sms_best_model.pkl
│   ├── job_baseline_model.pkl
│   ├── job_tuned_model.pkl
│   ├── job_feature_config.pkl
│   └── job_threshold.pkl
│
├── reports/
│   ├── job_visualizations/
│   ├── job_final_metrics.csv
│   ├── sms_final_metrics.csv
│   ├── job_confusion_matrix.png
│   └── sms_confusion_matrix.png
│
├── src/
│   ├── sms_eda.py
│   ├── sms_preprocessing.py
│   ├── sms_visualization.py
│   ├── sms_split.py
│   ├── sms_training.py
│   ├── sms_tuning.py
│   ├── sms_evaluation.py
│   ├── sms_prediction.py
│   ├── sms_rules.py
│   ├── job_eda.py
│   ├── job_preprocessing.py
│   ├── job_visualization.py
│   ├── job_features.py
│   ├── job_split.py
│   ├── job_training.py
│   ├── job_tuning.py
│   ├── job_threshold.py
│   └── job_evaluation.py
│
├── scamshield_web.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation and Setup

Download or clone the repository and open its main directory.

### Step 1 — Create a virtual environment

```bash
python -m venv .venv
```

### Step 2 — Activate the virtual environment

Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS

```bash
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4 — Run the application

```bash
python scamshield_web.py
```

The application starts a local Python web server and opens
the website in the default browser.

Use trusted model files and matching library versions.

---

## 🔬 Reproducing the Experiments

To retrain the models, download the original datasets and
place them in the following locations.

- data/raw/sms_spam.tsv
- data/raw/fake_job_postings.csv

Create the data/processed and reports directories if required.

### SMS Detection Pipeline

```bash
python src/sms_eda.py
python src/sms_preprocessing.py
python src/sms_visualization.py
python src/sms_split.py
python src/sms_training.py
python src/sms_tuning.py
python src/sms_evaluation.py
```

### Fake Job Detection Pipeline

```bash
python src/job_eda.py
python src/job_preprocessing.py
python src/job_visualization.py
python src/job_features.py
python src/job_split.py
python src/job_training.py
python src/job_tuning.py
python src/job_threshold.py
python src/job_evaluation.py
```

---

## ⚠️ Limitations

- SMS spam classification does not establish whether a
  message constitutes financial fraud.
- Predictions may contain false positives and false negatives.
- The current models primarily support English content.
- Missing job information may affect classification quality.
- Rule-based warning indicators require contextual verification.
- Performance on new or evolving scams may differ from
  historical testing results.

---

## 🔮 Future Enhancements

- Phishing URL detection
- Email phishing detection
- Urdu and Roman Urdu scam detection
- PyTorch-based deep learning models
- MLflow experiment tracking
- Explainable AI using feature attribution
- Browser extension integration
- Multimodal fraud detection

---
## 👩‍💻 Project Contributors

| Sr. No. | Student Name | Registration Number |
|:-------:|--------------|:-------------------:|
| 01 | Maryam Noor | 2025-AI-132 |
| 02 | Afia Javed | 2025-AI-128 |
| 03 | Arooj Fatima | 2025-AI-121 |
| 04 | Fizza Shabbir | 2025-AI-135 |

**Department of Artificial Intelligence**

University of Engineering and Technology, Lahore

---

## 🎓 Academic Information

**Project:** ScamShield AI

**Course:** Programming for Artificial Intelligence

**Degree:** BS Artificial Intelligence

**University:** University of Engineering and Technology, Lahore

---

## Disclaimer

ScamShield AI is an educational machine learning application.
Its predictions are intended to support independent
verification and digital safety awareness. A prediction
cannot guarantee the legitimacy or safety of any message
or employment opportunity.

---

<div align="center">

### ScamShield AI

Building a safer digital experience through Artificial Intelligence.

</div>
