import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load engineered dataset
df = pd.read_csv(DATA_DIR / "jobs_features.csv")

print("=" * 60)
print("SCAMSHIELD AI - JOB DATASET SPLITTING")
print("=" * 60)

print("\nOriginal dataset shape:")
print(df.shape)

# Target column
TARGET = "fraudulent"

# Remove invalid target values
df = df[df[TARGET].isin([0, 1])].copy()

# Handle missing combined text
df["combined_text"] = (
    df["combined_text"].fillna("").astype(str)
)

# Create normalized text for duplicate checking
df["_duplicate_key"] = (
    df["combined_text"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Remove empty advertisements
df = df[df["_duplicate_key"] != ""].copy()

# Remove conflicting labels for identical text
label_counts = (
    df.groupby("_duplicate_key")[TARGET]
    .transform("nunique")
)

conflicting_rows = int((label_counts > 1).sum())

df = df[label_counts == 1].copy()

print("\nConflicting label rows removed:")
print(conflicting_rows)

# Remove duplicate advertisements
before = len(df)

df = df.drop_duplicates(
    subset=["_duplicate_key"]
).copy()

print("\nDuplicate advertisements removed:")
print(before - len(df))

# Stratified training and testing split
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df[TARGET]
)

# Verify that identical text is not shared
# between training and testing datasets
overlap = set(
    train_df["_duplicate_key"]
).intersection(
    test_df["_duplicate_key"]
)

assert len(overlap) == 0, "Data leakage detected!"

print("\nDuplicate text overlap:", len(overlap))

# Remove temporary duplicate checking column
train_df = train_df.drop(
    columns=["_duplicate_key"]
)

test_df = test_df.drop(
    columns=["_duplicate_key"]
)

# Reset indexes
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# Display dataset statistics
print("\nTotal usable advertisements:", len(df))

print("\nTraining advertisements:", len(train_df))
print("Testing advertisements:", len(test_df))

print("\nTraining dataset shape:")
print(train_df.shape)

print("\nTesting dataset shape:")
print(test_df.shape)

# Class distributions
print("\nTraining label distribution:")
print(train_df[TARGET].value_counts())

print("\nTesting label distribution:")
print(test_df[TARGET].value_counts())

print("\nTraining class percentages:")
print(
    train_df[TARGET]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nTesting class percentages:")
print(
    test_df[TARGET]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# Save training and testing datasets
train_df.to_csv(
    DATA_DIR / "jobs_train.csv",
    index=False
)

test_df.to_csv(
    DATA_DIR / "jobs_test.csv",
    index=False
)

# Create splitting summary report
summary = pd.DataFrame({
    "Dataset": ["Training", "Testing"],
    "Total_Records": [
        len(train_df),
        len(test_df)
    ],
    "Legitimate_Jobs": [
        (train_df[TARGET] == 0).sum(),
        (test_df[TARGET] == 0).sum()
    ],
    "Fraudulent_Jobs": [
        (train_df[TARGET] == 1).sum(),
        (test_df[TARGET] == 1).sum()
    ],
    "Percentage": [
        round(len(train_df) / len(df) * 100, 2),
        round(len(test_df) / len(df) * 100, 2)
    ]
})

print("\nDataset splitting summary:")
print(summary.to_string(index=False))

# Save summary report
summary.to_csv(
    REPORT_DIR / "job_split_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("Job dataset splitting completed successfully!")
print("Training dataset saved successfully!")
print("Testing dataset saved successfully!")
print("Split summary report saved successfully!")
print("=" * 60)