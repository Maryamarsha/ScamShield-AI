import pandas as pd
import re
import html
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/raw/fake_job_postings.csv"
OUTPUT_PATH = BASE_DIR / "data/processed/jobs_cleaned.csv"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

original_count = len(df)

print("=" * 60)
print("SCAMSHIELD AI - JOB DATA PREPROCESSING")
print("=" * 60)

print("\nOriginal dataset shape:", df.shape)

# 1. Remove unnecessary identifier
df = df.drop(columns=["job_id"], errors="ignore")

# 2. Validate target labels
df["fraudulent"] = pd.to_numeric(
    df["fraudulent"],
    errors="coerce"
)

df = df[df["fraudulent"].isin([0, 1])].copy()

df["fraudulent"] = df["fraudulent"].astype(int)

invalid_count = original_count - len(df)

# 3. Define text columns
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# 4. Define categorical columns
categorical_columns = [
    "location",
    "department",
    "salary_range",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

# 5. Define numerical columns
numerical_columns = [
    "telecommuting",
    "has_company_logo",
    "has_questions"
]

# 6. Text cleaning function
def clean_text(text):

    if pd.isna(text):
        return ""

    text = html.unescape(str(text))

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove unnecessary whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# 7. Clean textual information
for column in text_columns:

    if column in df.columns:

        df[column] = df[column].apply(clean_text)


# 8. Clean categorical information
for column in categorical_columns:

    if column in df.columns:

        df[column] = (
            df[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        df[column] = df[column].replace(
            "", "Unknown"
        )


# 9. Validate numerical features
for column in numerical_columns:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        # Invalid values remain missing
        df[column] = df[column].where(
            df[column].isin([0, 1])
        )


# 10. Identify duplicate advertisement content
feature_columns = [
    col for col in df.columns
    if col != "fraudulent"
]

# Normalize text for duplicate detection
duplicate_data = df[feature_columns].copy()

for column in text_columns + categorical_columns:

    if column in duplicate_data.columns:

        duplicate_data[column] = (
            duplicate_data[column]
            .astype(str)
            .str.lower()
        )

# Generate content identifiers
content_hash = pd.util.hash_pandas_object(
    duplicate_data,
    index=False
)

# Identify conflicting labels
label_counts = df.groupby(
    content_hash
)["fraudulent"].transform("nunique")

conflict_mask = label_counts > 1

conflicting_count = int(conflict_mask.sum())

df = df.loc[~conflict_mask].copy()

content_hash = content_hash.loc[df.index]

# Remove remaining duplicates
duplicate_mask = content_hash.duplicated()

duplicate_count = int(duplicate_mask.sum())

df = df.loc[~duplicate_mask].copy()

df = df.reset_index(drop=True)

# 11. Display cleaned dataset information
print("\nInvalid target rows removed:", invalid_count)

print(
    "Conflicting label rows removed:",
    conflicting_count
)

print("Duplicate rows removed:", duplicate_count)

print("\nCleaned dataset shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

# 12. Display class distribution
print("\nClass distribution:")
print(df["fraudulent"].value_counts())

print("\nClass distribution percentage:")
print(
    df["fraudulent"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# 13. Save cleaned dataset
df.to_csv(
    OUTPUT_PATH,
    index=False
)

# 14. Save preprocessing report
summary = pd.DataFrame({
    "Metric": [
        "Original records",
        "Invalid target rows removed",
        "Conflicting label rows removed",
        "Duplicate rows removed",
        "Final records",
        "Legitimate jobs",
        "Fraudulent jobs"
    ],
    "Value": [
        original_count,
        invalid_count,
        conflicting_count,
        duplicate_count,
        len(df),
        (df["fraudulent"] == 0).sum(),
        (df["fraudulent"] == 1).sum()
    ]
})

summary.to_csv(
    REPORT_DIR / "job_preprocessing_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("Job preprocessing completed successfully!")
print("Cleaned dataset saved successfully!")
print("Preprocessing report saved successfully!")
print("=" * 60)