import json
from pathlib import Path

import joblib

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Function to extract features from dataset
from src.features.extract_features import load_partition


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    print("Loading training data...")
    X_train, y_train = load_partition("train")

    print("Loading validation data...")
    X_validation, y_validation = load_partition("validation")

    print("\nTraining Logistic Regression baseline...")

    # Logistic regression model
    model = Pipeline([
        ("vectorizer", DictVectorizer(sparse=True)),
        ("scaler", StandardScaler(with_mean=False)),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    # Fit using training data
    model.fit(X_train, y_train)

    print("\nEvaluating validation data...")

    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]

    print("\nValidation Results")
    print("==================")

    print(f"Accuracy:  {accuracy_score(y_validation, predictions):.4f}")
    print(f"Precision: {precision_score(y_validation, predictions):.4f}")
    print(f"Recall:    {recall_score(y_validation, predictions):.4f}")
    print(f"F1-score:  {f1_score(y_validation, predictions):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_validation, probabilities):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_validation, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_validation, predictions))

    # Save trained model
    output_dir = PROJECT_ROOT / "models" / "trained"
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        output_dir / "logistic_regression_baseline.joblib"
    )

    print("\nBaseline model saved successfully.")


if __name__ == "__main__":
    main()
