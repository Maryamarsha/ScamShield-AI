import joblib
from pathlib import Path
from sms_rules import analyze_message

# Locate the saved model
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "sms_best_model.pkl"

# Load existing trained model
model = joblib.load(MODEL_PATH)


# Hybrid prediction function
def predict_sms(message):

    # Machine learning prediction
    prediction = int(model.predict([message])[0])

    probabilities = model.predict_proba([message])[0]

    spam_probability = float(probabilities[1])

    # Rule-based analysis
    rule_result = analyze_message(message)

    warnings = rule_result["warnings"]

    warning_count = rule_result["warning_count"]

    # Combine ML and rule-based detection
    if spam_probability >= 0.75 or warning_count >= 3:

        result = "Potential Scam or Spam"
        risk = "High"

    elif prediction == 1 or spam_probability >= 0.40 or warning_count >= 1:

        result = "Suspicious Message"
        risk = "Medium"

    else:

        result = "Likely Normal"
        risk = "Low"

    return {
        "prediction": result,

        "spam_probability": round(
            spam_probability * 100, 2
        ),

        "risk_level": risk,

        "warnings": warnings,

        "warning_count": warning_count
    }


# Interactive testing
if __name__ == "__main__":

    print("=" * 50)
    print("       SCAMSHIELD AI - SMS DETECTOR")
    print("       Hybrid Scam Detection System")
    print("=" * 50)

    while True:

        message = input(
            "\nEnter a message (or type exit): "
        ).strip()

        if message.lower() == "exit":

            print("Thank you for using ScamShield AI!")
            break

        if not message:

            print("Please enter a valid message.")
            continue

        result = predict_sms(message)

        print("\nPrediction:", result["prediction"])

        print(
            "ML Spam Score:",
            result["spam_probability"],
            "%"
        )

        print("Combined Risk Level:", result["risk_level"])

        print(
            "Warning Indicators:",
            result["warning_count"]
        )

        if result["warnings"]:

            print("\nReasons for suspicion:")

            for warning in result["warnings"]:

                print("-", warning)

        else:

            print("\nNo predefined warning indicators found.")

        # Safety recommendations
        if result["risk_level"] == "High":

            print(
                "\nAdvice: Do not share personal "
                "information or send money. "
                "Verify the sender independently."
            )

        elif result["risk_level"] == "Medium":

            print(
                "\nAdvice: Proceed cautiously "
                "and verify the message."
            )

        else:

            print(
                "\nAdvice: Remain cautious. "
                "No prediction guarantees safety."
            )