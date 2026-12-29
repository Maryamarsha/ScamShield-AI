from pathlib import Path
import joblib
import pandas as pd

from scamshield_web import analyze_sms, analyze_job


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ==========================================
# 1. Reload saved models
# ==========================================

heading("SCAMSHIELD AI - PROJECT 2 VIVA DEMO")

sms_model = joblib.load(
    MODEL_DIR / "sms_best_model.pkl"
)

job_model = joblib.load(
    MODEL_DIR / "job_tuned_model.pkl"
)

job_config = joblib.load(
    MODEL_DIR / "job_feature_config.pkl"
)

job_threshold = joblib.load(
    MODEL_DIR / "job_threshold.pkl"
)

print("SMS model loaded successfully")
print("Job model loaded successfully")
print("Feature configuration loaded successfully")
print("Decision threshold loaded successfully")


# ==========================================
# 2. Display Pipeline steps
# ==========================================

heading("SMS CLASSIFICATION PIPELINE")

print("Model type:", type(sms_model).__name__)

if hasattr(sms_model, "named_steps"):
    for name, step in sms_model.named_steps.items():
        print(name, "->", type(step).__name__)


heading("JOB CLASSIFICATION PIPELINE")

print("Model type:", type(job_model).__name__)

if hasattr(job_model, "named_steps"):
    for name, step in job_model.named_steps.items():
        print(name, "->", type(step).__name__)


# ==========================================
# 3. Display feature configuration
# ==========================================

heading("JOB FEATURE CONFIGURATION")

for feature in job_config["feature_columns"]:
    print("-", feature)

print("\nTotal features:",
      len(job_config["feature_columns"]))

print("\nThreshold settings:")
print(job_threshold)


# ==========================================
# 4. Display saved evaluation results
# ==========================================

heading("FINAL EVALUATION RESULTS")

for filename in [
    "sms_final_metrics.csv",
    "job_final_metrics.csv"
]:
    path = REPORT_DIR / filename

    if path.exists():
        print("\n", filename)
        results = pd.read_csv(path)
        print(results.to_string(index=False))


# ==========================================
# 5. Direct prediction with saved Pipeline
# ==========================================

heading("DIRECT SMS PIPELINE PREDICTION")

message = input("Enter a new SMS message: ").strip()

if message:
    prediction = sms_model.predict([message])

    print("\nInput:", message)
    print("Raw model prediction:", prediction[0])

    if hasattr(sms_model, "predict_proba"):
        probabilities = sms_model.predict_proba([message])[0]

        print("\nClass probabilities:")

        for label, probability in zip(
            sms_model.classes_,
            probabilities
        ):
            print(f"{label}: {probability:.2%}")


# ==========================================
# 6. Interactive application demonstration
# ==========================================

while True:

    heading("LIVE PREDICTION MENU")

    print("1. Analyze SMS")
    print("2. Analyze Job Advertisement")
    print("3. Exit")

    choice = input("\nEnter your choice: ").strip()

    if choice == "1":

        message = input("\nEnter SMS: ").strip()

        if not message:
            print("Please enter a message.")
            continue

        result = analyze_sms(message)

        heading("SMS PREDICTION RESULT")

        for key, value in result.items():
            print(f"{key}: {value}")

    elif choice == "2":

        title = input("\nEnter job title: ").strip()

        description = input(
            "Enter job description: "
        ).strip()

        if not description:
            print("Please enter a description.")
            continue

        job_data = {
            "title": title,
            "description": description,
            "company_profile": "",
            "requirements": "",
            "benefits": "",
            "salary_range": "Unknown",
            "employment_type": "Unknown",
            "required_experience": "Unknown",
            "required_education": "Unknown",
            "industry": "Unknown",
            "function": "Unknown",
            "telecommuting": "Unknown",
            "has_company_logo": "Unknown",
            "has_questions": "Unknown"
        }

        result = analyze_job(job_data)

        heading("JOB PREDICTION RESULT")

        for key, value in result.items():
            print(f"{key}: {value}")

    elif choice == "3":

        print("\nDemonstration completed.")
        break

    else:

        print("Invalid choice. Try again.")
