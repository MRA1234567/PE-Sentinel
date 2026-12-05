import json
from pathlib import Path

# Finds root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Exctract general PE features
def load_partition(partition):
    file_path = (
        PROJECT_ROOT
        / "dataset"
        / "processed"
        / partition
    )
    
    if partition == "train":
        file_paths = sorted(
            partition_dir.glob("train_part*.jsonl")
        )

    else:
        file_paths = [
            partition_dir / f"{partition}.jsonl"
        ]

    features = []
    labels = []

    # Process each file in the partition
    for file_path in file_paths:
        print(f"Loading {file_path.name}...")

        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                feature_record = {}

                general = record.get("general", {})

                # Extract bool and int features, convert bool to int
                for name, value in general.items():
                    if isinstance(value, bool):
                        feature_record[name] = int(value)

                    elif isinstance(value, (int, float)):
                        feature_record[name] = value

                    else:
                        raise ValueError(
                            f"Invalid general feature '{name}' "
                            f"in {file_path.name}"
                        )

                features.append(feature_record)
                labels.append(record["label"])

    print(
        f"Loaded {len(features):,} records "
        f"from {len(file_paths)} file(s)."
    )
    return features, labels