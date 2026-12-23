import pandas as pd
from pathlib import Path

# Locate project folders
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "fake_job_postings.csv"

REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("SCAMSHIELD AI - FAKE JOB DETECTION")
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 1. Dataset dimensions
print("\nDataset shape:")
print(df.shape)

print("\nTotal job advertisements:", len(df))
print("Total columns:", len(df.columns))

# 2. Display first five records
print("\nFirst five records:")
print(df.head())

# 3. Column names
print("\nColumn names:")
print(df.columns.tolist())

# 4. Dataset information
print("\nDataset information:")
df.info()

# 5. Data types
print("\nData types:")
print(df.dtypes)

# 6. Missing values
missing = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

missing = missing.sort_values(
    "Missing_Percentage",
    ascending=False
)

print("\nMissing values analysis:")
print(missing)

# Save missing values report
missing.to_csv(
    REPORT_DIR / "job_missing_values.csv"
)

# 7. Duplicate records
print("\nExact duplicate rows:")
print(df.duplicated().sum())

# Check duplicates excluding unique job ID
features = df.drop(
    columns=["job_id", "fraudulent"],
    errors="ignore"
)

print("\nDuplicate job content:")
print(features.duplicated().sum())

# 8. Target variable distribution
print("\nTarget distribution:")
print(df["fraudulent"].value_counts())

print("\nTarget distribution percentage:")
print(
    df["fraudulent"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# 9. Real and fake job counts
real_jobs = (df["fraudulent"] == 0).sum()
fake_jobs = (df["fraudulent"] == 1).sum()

print("\nLegitimate jobs:", real_jobs)
print("Fraudulent jobs:", fake_jobs)

# 10. Categorical feature analysis
categorical_columns = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

for column in categorical_columns:

    if column in df.columns:

        print(f"\nDistribution of {column}:")

        print(
            df[column]
            .value_counts(dropna=False)
            .head(10)
        )

# 11. Numerical feature statistics
print("\nNumerical feature statistics:")
print(df.describe())

# 12. Save dataset summary
summary = pd.DataFrame({
    "Metric": [
        "Total records",
        "Total columns",
        "Legitimate jobs",
        "Fraudulent jobs",
        "Exact duplicate rows",
        "Duplicate job content"
    ],
    "Value": [
        len(df),
        len(df.columns),
        real_jobs,
        fake_jobs,
        df.duplicated().sum(),
        features.duplicated().sum()
    ]
})

summary.to_csv(
    REPORT_DIR / "job_dataset_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("Fake job dataset EDA completed successfully!")
print("EDA reports saved successfully!")
print("=" * 60)