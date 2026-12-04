import json
from pathlib import Path

from sklearn.model_selection import train_test_split


# Finds root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset" / "ember2018"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"

# Fixed seed
RANDOM_STATE = 123


def load_labelled_data():
    records = []

    # Find dataset json files
    for file_path in sorted(DATASET_DIR.glob("train_features_*.jsonl")):
        print(f"Reading {file_path.name}...")

        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)

                # Ignore unlabelled records
                if record["label"] in (0, 1):
                    records.append(record)

    return records
    
def save_records_in_parts(records, output_dir, filename_prefix):
    output_dir.mkdir(parents=True, exist_ok=True)

    max_size_bytes = 1900000000

    part_number = 1
    current_size = 0
    current_file = None

    try:
        for record in records:
            # Convert record to JSONL bytes
            line = (json.dumps(record) + "\n").encode("utf-8")

            # Start a new file if the next record exceeds the limit
            if current_file is None or current_size + len(line) > max_size_bytes:

                if current_file is not None:
                    current_file.close()

                output_path = (
                    output_dir /
                    f"{filename_prefix}_part{part_number}.jsonl"
                )

                current_file = open(output_path, "wb")

                print(f"Creating {output_path.name}")

                part_number += 1
                current_size = 0

            current_file.write(line)
            current_size += len(line)

    finally:
        if current_file is not None:
            current_file.close()

    print(f"\nCreated {part_number - 1} training file(s).")   


def save_records(records, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")


def main():
    print("Loading labelled EMBER records...")
    records = load_labelled_data()

    labels = [record["label"] for record in records]

    print(f"\nTotal labelled records: {len(records):,}")

    # First split: 70% training, 30% remaining
    train_records, remaining_records = train_test_split(
        records,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    # Second split: 5% validation, 25% test
    remaining_labels = [record["label"] for record in remaining_records]

    validation_records, test_records = train_test_split(
        remaining_records,
        test_size=0.8333333333,
        random_state=RANDOM_STATE,
        stratify=remaining_labels
    )

    # Create output directories
    for partition in ["train", "validation", "test"]:
        (OUTPUT_DIR / partition).mkdir(parents=True, exist_ok=True)

    save_records_in_parts(train_records, OUTPUT_DIR / "train", "train")
    save_records(validation_records, OUTPUT_DIR / "validation" / "validation.jsonl")
    save_records(test_records, OUTPUT_DIR / "test" / "test.jsonl")

    print("\nDataset split complete!")

    # Label split data
    for name, partition in [
        ("Training", train_records),
        ("Validation", validation_records),
        ("Test", test_records)
    ]:
        benign = sum(r["label"] == 0 for r in partition)
        malicious = sum(r["label"] == 1 for r in partition)

        print(
            f"{name}: {len(partition):,} "
            f"(Benign: {benign:,}, Malicious: {malicious:,})"
        )


if __name__ == "__main__":
    main()
