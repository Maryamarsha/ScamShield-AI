import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/jobs_cleaned.csv"

RAW_PATH = BASE_DIR / "data/raw/fake_job_postings.csv"

REPORT_DIR = BASE_DIR / "reports/job_visualizations"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
df = pd.read_csv(DATA_PATH)
raw_df = pd.read_csv(RAW_PATH)

# Create readable category labels
df["category"] = df["fraudulent"].map({
    0: "Legitimate",
    1: "Fraudulent"
})

# Graph styling
plt.style.use("ggplot")

colors = ["#16a085", "#e74c3c"]

print("=" * 60)
print("SCAMSHIELD AI - JOB DATA VISUALIZATION")
print("=" * 60)


# GRAPH 1: Class distribution

counts = df["category"].value_counts().reindex(
    ["Legitimate", "Fraudulent"]
)

plt.figure(figsize=(8, 6))

bars = plt.bar(
    counts.index,
    counts.values,
    color=colors
)

plt.bar_label(bars)

plt.title("Real vs Fake Job Advertisements")
plt.xlabel("Job Category")
plt.ylabel("Number of Advertisements")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "01_class_distribution.png",
    dpi=300
)

plt.close()


# GRAPH 2: Class percentage

plt.figure(figsize=(8, 6))

plt.pie(
    counts.values,
    labels=counts.index,
    autopct="%1.2f%%",
    colors=colors,
    startangle=90,
    explode=[0, 0.08]
)

plt.title("Job Advertisement Class Distribution")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "02_class_percentage.png",
    dpi=300
)

plt.close()


# GRAPH 3: Description length comparison

df["description_length"] = (
    df["description"]
    .fillna("")
    .astype(str)
    .str.len()
)

legitimate = df.loc[
    df["fraudulent"] == 0,
    "description_length"
]

fraudulent = df.loc[
    df["fraudulent"] == 1,
    "description_length"
]

plt.figure(figsize=(9, 6))

plt.boxplot(
    [legitimate, fraudulent],
    tick_labels=["Legitimate", "Fraudulent"],
    showfliers=False
)

plt.title("Job Description Length Comparison")
plt.ylabel("Number of Characters")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "03_description_length.png",
    dpi=300
)

plt.close()


# GRAPH 4: Company logo and fraud rate

logo_analysis = (
    df.groupby("has_company_logo")["fraudulent"]
    .mean()
    .mul(100)
)

logo_analysis.index = logo_analysis.index.map({
    0: "No Company Logo",
    1: "Has Company Logo"
})

plt.figure(figsize=(8, 6))

bars = plt.bar(
    logo_analysis.index,
    logo_analysis.values,
    color=["#e67e22", "#3498db"]
)

plt.bar_label(bars, fmt="%.2f%%")

plt.title("Fraud Rate by Company Logo Availability")
plt.ylabel("Fraudulent Advertisements (%)")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "04_company_logo_analysis.png",
    dpi=300
)

plt.close()


# GRAPH 5: Missing information in original dataset

missing = (
    raw_df.isnull()
    .mean()
    .mul(100)
)

missing = missing[missing > 0]

missing = missing.sort_values()

plt.figure(figsize=(10, 7))

plt.barh(
    missing.index,
    missing.values,
    color="#8e44ad"
)

plt.title("Missing Information in Original Dataset")
plt.xlabel("Missing Values (%)")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "05_missing_values.png",
    dpi=300
)

plt.close()


# GRAPH 6: Fraud rate by employment type

employment_analysis = (
    df.groupby("employment_type")["fraudulent"]
    .agg(["mean", "count"])
)

# Avoid misleading rates from very small groups
employment_analysis = employment_analysis[
    employment_analysis["count"] >= 30
]

employment_analysis["fraud_rate"] = (
    employment_analysis["mean"] * 100
)

employment_analysis = employment_analysis.sort_values(
    "fraud_rate"
)

plt.figure(figsize=(10, 6))

bars = plt.barh(
    employment_analysis.index,
    employment_analysis["fraud_rate"],
    color="#2980b9"
)

plt.bar_label(bars, fmt="%.2f%%", padding=3)

plt.xlim(
    0,
    max(1, employment_analysis["fraud_rate"].max() * 1.2)
)

plt.title("Fraud Rate by Employment Type")
plt.xlabel("Fraudulent Advertisements (%)")
plt.ylabel("Employment Type")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "06_employment_type_analysis.png",
    dpi=300
)

plt.close()


# Print dataset statistics

print("\nCleaned dataset shape:")
print(df.shape)

print("\nJob category counts:")
print(counts)

print("\nClass percentages:")
print(
    df["category"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nDescription length statistics:")
print(
    df.groupby("category")["description_length"]
    .describe()
)

print("\nFraud rate by company logo:")
print(logo_analysis)

print("\nEmployment type analysis:")
print(employment_analysis)

print("\n" + "=" * 60)
print("All 6 visualization graphs saved successfully!")
print("Graphs location:", REPORT_DIR)
print("=" * 60)