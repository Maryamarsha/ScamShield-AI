import re

# Suspicious phrase categories
SCAM_RULES = {

    "Unrealistic financial promises": [
        "earn money from home",
        "guaranteed income",
        "easy money",
        "double your money",
        "get rich quick",
        "earn money daily"
    ],

    "Suspicious employment offers": [
        "no experience required",
        "instant hiring",
        "guaranteed job",
        "no interview required"
    ],

    "Urgency and pressure": [
        "register today",
        "act now",
        "limited time",
        "urgent action required",
        "offer expires"
    ],

    "Prize and lottery claims": [
        "you have won",
        "claim your prize",
        "lottery winner",
        "free cash reward",
        "claim your reward"
    ],

    "Account verification requests": [
        "account suspended",
        "account has been suspended",
        "verify your account",
        "account will be blocked"
    ],

    "Advance payment requests": [
        "registration fee",
        "processing fee",
        "upfront payment",
        "security deposit",
        "pay before joining"
    ],

    "Sensitive information requests": [
        "share your otp",
        "send your password",
        "provide your pin",
        "share your bank details"
    ]
}


# Analyze suspicious indicators
def analyze_message(message):

    text = " ".join(message.lower().split())

    warnings = []

    # Check suspicious phrases
    for category, phrases in SCAM_RULES.items():

        for phrase in phrases:

            if phrase in text:

                warnings.append(category)

                break

    # Check shortened URLs
    if re.search(
        r"(?:bit\.ly|tinyurl\.com|t\.co)/",
        text
    ):
        warnings.append("Shortened URL detected")

    # Count independent warning categories
    warning_count = len(warnings)

    # Determine rule-based risk
    if warning_count >= 3:
        risk = "High"

    elif warning_count >= 1:
        risk = "Medium"

    else:
        risk = "Low"

    return {
        "warnings": warnings,
        "warning_count": warning_count,
        "rule_risk": risk
    }