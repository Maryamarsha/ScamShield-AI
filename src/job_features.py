import pandas as pd
import re
import html
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/jobs_cleaned.csv"

OUTPUT_PATH = BASE_DIR / "data/processed/jobs_features.csv"

REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Text columns
TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Suspicious language patterns
WARNING_PATTERNS = {
    "easy_money": (
        r"\b(?:earn money|easy money|quick money|"
        r"fast cash|unlimited income|"
        r"guaranteed income)\b"
    ),

    "upfront_payment": (
        r"\b(?:registration fee|processing fee|"
        r"training fee|upfront payment|"
        r"security deposit|application fee)\b"
    ),

    "no_experience": (
        r"\b(?:no experience|"
        r"no qualifications required|"
        r"no skills required)\b"
    ),

    "urgency": (
        r"\b(?:apply immediately|urgent hiring|"
        r"limited time|act now|"
        r"start immediately|register today)\b"
    ),

    "personal_information": (
        r"\b(?:bank details|bank account|"
        r"credit card|social security number|"
        r"passport number|cnic|otp)\b"
    ),

    "remote_work": (
        r"\b(?:work from home|"
        r"work remotely|home based)\b"
    ),

    "external_contact": (
        r"\b(?:whatsapp|telegram|"
        r"contact directly|text us)\b"
    )
}
# Clean individual text values
def clean_text(value):

    if pd.isna(value):
        return ""

    value = html.unescape(str(value))

    value = re.sub(r"<[^>]+>", " ", value)

    value = re.sub(r"\s+", " ", value)

    return value.strip()


# Reusable feature engineering function
def create_job_features(data):

    df = data.copy()

    # 1. Handle missing text columns
    for column in TEXT_COLUMNS:

        if column not in df.columns:
            df[column] = ""

        df[column] = df[column].apply(clean_text)

    # 2. Combine all text fields
    df["combined_text"] = (
        df[TEXT_COLUMNS]
        .agg(" ".join, axis=1)
        .str.strip()
    )

    # 3. Text length features
    for column in TEXT_COLUMNS:

        df[column + "_length"] = (
            df[column].str.len()
        )

    # 4. Total character count
    df["total_characters"] = (
        df["combined_text"].str.len()
    )

    # 5. Total word count
    df["word_count"] = (
        df["combined_text"]
        .str.split()
        .str.len()
    )

    # 6. Exclamation mark count
    df["exclamation_count"] = (
        df["combined_text"].str.count(r"!")
    )

    # 7. Question mark count
    df["question_count"] = (
        df["combined_text"].str.count(r"\?")
    )

    # 8. Number of digits
    df["digit_count"] = (
        df["combined_text"].str.count(r"\d")
    )

    # 9. Capital letter ratio
    df["uppercase_ratio"] = (
        df["combined_text"].str.count(r"[A-Z]")
        / df["total_characters"].clip(lower=1)
    )

    # 10. URL count
    df["url_count"] = (
        df["combined_text"]
        .str.count(
            r"(?i)https?://\S+|www\.\S+"
        )
    )

    # 11. Email address count
    df["email_count"] = (
        df["combined_text"]
        .str.count(
            r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
        )
    )

    # 12. Missing text information
    df["missing_text_fields"] = (
        df[TEXT_COLUMNS].eq("").sum(axis=1)
    )

    # 13. Salary availability
    if "salary_range" not in df.columns:
        df["salary_range"] = "Unknown"

    salary = (
        df["salary_range"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["has_salary_information"] = (
        ~salary.isin(["", "unknown", "nan"])
    ).astype(int)

    # 14. Suspicious language indicators
    for feature, pattern in WARNING_PATTERNS.items():

        df[feature] = (
            df["combined_text"]
            .str.contains(
                pattern,
                case=False,
                regex=True,
                na=False
            )
            .astype(int)
        )

    # 15. Total warning indicators
    df["warning_indicator_count"] = (
        df[list(WARNING_PATTERNS.keys())]
        .sum(axis=1)
    )

    return df


# Execute only when running this file directly
if __name__ == "__main__":

    print("=" * 60)
    print("SCAMSHIELD AI - ADVANCED FEATURE ENGINEERING")
    print("=" * 60)

    # Load cleaned dataset
    original_df = pd.read_csv(DATA_PATH)

    print("\nOriginal dataset shape:")
    print(original_df.shape)

    # Generate advanced features
    df = create_job_features(original_df)

    # Identify newly generated features
    new_features = [
        column for column in df.columns
        if column not in original_df.columns
    ]

    print("\nNew features created:")

    for number, feature in enumerate(
        new_features, start=1
    ):
        print(number, "-", feature)

    print("\nTotal new features:", len(new_features))

    print("\nUpdated dataset shape:")
    print(df.shape)

    # Analyze warning indicators
    warning_columns = list(
        WARNING_PATTERNS.keys()
    )

    warning_columns.append(
        "warning_indicator_count"
    )

    analysis = (
        df.groupby("fraudulent")[warning_columns]
        .mean()
        .round(4)
        .T
    )

    analysis.columns = [
        "Legitimate",
        "Fraudulent"
    ]

    print("\nWarning indicator analysis:")
    print(analysis)

    # Save feature analysis
    analysis.to_csv(
        REPORT_DIR / "job_feature_analysis.csv"
    )

    # Save engineered dataset
    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("Feature engineering completed successfully!")
    print("Engineered dataset saved successfully!")
    print("Feature analysis report saved successfully!")
    print("=" * 60)