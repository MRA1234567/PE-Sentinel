from pathlib import Path

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Finds root directory
project_dir = Path(__file__).resolve().parents[2]
dataset_dir = project_dir / "dataset" / "ember2018"

training_files = sorted(
    # Find dataset json files
    dataset_dir.glob("train_features_*.jsonl")
)

samples_per_file = 20_000

records = []

print("Starting feature exploration...\n")


for file_path in training_files:

    print(f"Processing: {file_path.name}")

    file_samples = 0

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            if file_samples >= samples_per_file:
                break

            sample = json.loads(line)

            if sample["label"] in [0, 1]:
                general = sample["general"]

                records.append({
                    "label": sample["label"],
                    "size": general["size"],
                    "vsize": general["vsize"],
                    "has_debug": general["has_debug"],
                    "exports": general["exports"],
                    "imports": general["imports"],
                    "has_relocations": general["has_relocations"],
                    "has_resources": general["has_resources"],
                    "has_signature": general["has_signature"],
                    "has_tls": general["has_tls"]
                })

                file_samples += 1


df = pd.DataFrame(records)

print("\nExploration completed.")
print("Total labelled samples:", len(df))

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nFeature information:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())


output_dir = project_dir / "dataset" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "general_features_sample.csv"

df.to_csv(output_file, index=False)

print("\nSample saved to:", output_file)

# Load previously extracted sample
csv_file = (
    project_dir
    / "dataset"
    / "processed"
    / "general_features_sample.csv"
)

df2 = pd.read_csv(csv_file)

# Convert labels into readable names
df2["class"] = df2["label"].map({
    0: "Benign",
    1: "Malicious"
})


sns.set_theme(style="whitegrid")

# File size plot
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df2,
    x="size",
    hue="class",
    bins=50,
    log_scale=(True, False),
    element="step",
    stat="density",
    common_norm=False
)

plt.title("File Size Distribution: Benign vs Malicious")
plt.xlabel("File Size (bytes, logarithmic scale)")
plt.ylabel("Density")
plt.tight_layout()

plt.savefig(
    project_dir / "dataset" / "processed" / "file_size_distribution.png",
    dpi=300
)

plt.show()

# Virutal size plot
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df2,
    x="vsize",
    hue="class",
    bins=50,
    log_scale=(True, False),
    element="step",
    stat="density",
    common_norm=False
)

plt.title("Virtual Size Distribution: Benign vs Malicious")
plt.xlabel("Virtual Size (bytes, logarithmic scale)")
plt.ylabel("Density")
plt.tight_layout()

plt.savefig(
    project_dir / "dataset" / "processed" / "virtual_size_distribution.png",
    dpi=300
)

plt.show()

# Define binary features
binary_features = [
    "has_debug",
    "has_relocations",
    "has_resources",
    "has_signature",
    "has_tls"
]

feature_percentages = (
    df2.groupby("class")[binary_features]
    .mean()
    .mul(100)
)

print("\nBinary Feature Presence (%)")
print("=========================")

print(feature_percentages.round(2))

feature_counts = (
    df2.groupby("class")[binary_features]
    .sum()
    .astype(int)
)

print("\nBinary Feature Counts (present)")
print("============================")

print(feature_counts)


plot_data = (
    feature_percentages
    .reset_index()
    .melt(
        id_vars="class",
        var_name="feature",
        value_name="percentage"
    )
)

sns.set_theme(style="whitegrid")

# Binary feature comparison
plt.figure(figsize=(12, 7))

sns.barplot(
    data=plot_data,
    x="feature",
    y="percentage",
    hue="class"
)

plt.title("Binary PE Features: Benign vs Malicious")
plt.xlabel("PE Feature")
plt.ylabel("Samples containing feature (%)")
plt.ylim(0, 100)

plt.xticks(rotation=25, ha="right")
plt.legend(title="Class")

plt.tight_layout()

plt.savefig(
    project_dir / "dataset" / "processed" / "binary_feature_comparison.png", 
    dpi=300
)

plt.show()


percentage_file = (
    project_dir
    / "dataset"
    / "processed"
    / "binary_feature_percentages.csv"
)

feature_percentages.to_csv(percentage_file)


print("Graphs generated successfully")
