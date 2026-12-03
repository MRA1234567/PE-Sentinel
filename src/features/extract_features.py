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
        / f"{partition}.jsonl"
    )

    features = []
    labels = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            feature_record = {}

            # Get the general feature group
            general = record.get("general", {})

            # Exctract bool and int features, converting bool to int
            for name, value in general.items():
                if isinstance(value, bool):
                    feature_record[name] = int(value)

                elif isinstance(value, (int, float)):
                    feature_record[name] = value
                    
                else:
                    raise ValueError(f"Invalid general features in {partition}")

            features.append(feature_record)
            labels.append(record["label"])

    return features, labels