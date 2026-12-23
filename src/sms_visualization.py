import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/processed/sms_cleaned.csv")

# Convert numerical labels into readable names
df["category"] = df["label"].map({
    0: "Ham",
    1: "Spam"
})

# Calculate message length
df["message_length"] = df["message"].str.len()

# Set graph style
sns.set_theme(style="whitegrid")

# Graph 1: Label distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="category",
    hue="category",
    palette=["#2ECC71", "#E74C3C"],
    legend=False
)

plt.title("SMS Message Distribution")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")
plt.tight_layout()

plt.savefig("reports/sms_distribution.png", dpi=300)
plt.close()

# Graph 2: Message length distribution
plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="message_length",
    hue="category",
    bins=50,
    kde=True
)

plt.title("SMS Message Length Distribution")
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig("reports/sms_length_distribution.png", dpi=300)
plt.close()

# Graph 3: Message length comparison
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="category",
    y="message_length",
    hue="category",
    legend=False
)

plt.title("Ham vs Spam Message Length")
plt.xlabel("Message Category")
plt.ylabel("Number of Characters")
plt.tight_layout()

plt.savefig("reports/sms_length_comparison.png", dpi=300)
plt.close()

# Display statistical summary
print("\nCleaned dataset shape:")
print(df.shape)

print("\nMessage category counts:")
print(df["category"].value_counts())

print("\nMessage length statistics:")
print(df.groupby("category")["message_length"].describe())

print("\nAll visualization graphs saved successfully!")