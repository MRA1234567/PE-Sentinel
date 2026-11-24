import json
from pathlib import Path
from collections import Counter

# Finds root directory
project_dir = Path(__file__).resolve().parents[2]
dataset_dir = project_dir / "dataset" / "ember2018"

training_files = sorted(
    # Find dataset json files
    dataset_dir.glob("train_features_*.jsonl")
)

# Statistics
total_records = 0
malformed_records = 0
missing_fields = 0
missing_hashes = 0
duplicate_hashes = 0
invalid_labels = 0

label_counts = Counter()
seen_hashes = set()

required_fields = {"sha256", "label"}

print("EMBER Dataset Quality Check")
print("=========================\n")

for file_path in training_files:

    print(f"Checking {file_path.name}...")

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            total_records += 1

            try:
                sample = json.loads(line)

            except json.JSONDecodeError:
                malformed_records += 1

            # Check required fields
            if not required_fields.issubset(sample.keys()):
                missing_fields += 1
            else:
                # Check labels
                label = sample["label"]

            if label not in [-1, 0, 1]:
                invalid_labels += 1
            else:
                label_counts[label] += 1

            # Check SHA256 hashes
            sha256 = sample["sha256"]

            if not sha256:
                missing_hashes += 1

            elif sha256 in seen_hashes:
                duplicate_hashes += 1

            else:
                seen_hashes.add(sha256)


# Display results
print("\nDataset Quality Results")
print("====================")

print("Total records:", f"{total_records:,}")
print("Malformed records:", f"{malformed_records:,}")
print("Missing required fields:", f"{missing_fields:,}")
print("Missing SHA256 hashes:", f"{missing_hashes:,}")
print("Duplicate SHA256 hashes:", f"{duplicate_hashes:,}")
print("Invalid labels:", f"{invalid_labels:,}")

print("\nLabel distribution:")

for label, count in sorted(label_counts.items()):
    print(f"Label {label}: {count:,}")

print("\nQuality check completed.")
