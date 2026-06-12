"""
Model Training & Evaluation Pipeline.

Usage:
    python -m src.models.train

Reads the raw dataset from data/raw/dataset.csv (or sample_dataset.csv),
extracts features, trains a RandomForestClassifier, evaluates it, and
saves the model + label encoder to data/processed/.

Dataset sources (produced by scripts/download_data.py):
    - PhishTank    online-valid.csv          → label: phishing
    - OpenPhish    free community feed        → label: phishing
    - Tranco       Top-1M legitimate domains  → label: legitimate
    - WhoisDS NRD  newly-registered domains   → label: suspected

Supports 2-class (phishing / legitimate) or 3-class
(phishing / legitimate / suspected) datasets transparently.
"""

import os
import sys
import json
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Add project root to path so we can import src.features
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.features.feature_engineering import (
    FEATURE_NAMES,
    extract_features_vector,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_PATH = os.path.join(PROCESSED_DIR, "model.joblib")
LABEL_ENCODER_PATH = os.path.join(PROCESSED_DIR, "label_encoder.joblib")
METRICS_PATH = os.path.join(PROCESSED_DIR, "metrics.json")

os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    """Load the dataset CSV. Falls back to sample_dataset.csv."""
    full_path = os.path.join(DATA_DIR, "dataset.csv")
    sample_path = os.path.join(DATA_DIR, "sample_dataset.csv")

    if os.path.exists(full_path):
        print(f"Loading full dataset from {full_path}")
        df = pd.read_csv(full_path)
    elif os.path.exists(sample_path):
        print(f"Full dataset not found. Loading sample from {sample_path}")
        df = pd.read_csv(sample_path)
    else:
        raise FileNotFoundError(
            "No dataset found. Run `python scripts/download_data.py` first."
        )

    # Basic validation
    assert "domain" in df.columns, "Dataset must have a 'domain' column."
    assert "label" in df.columns, "Dataset must have a 'label' column."

    df = df.dropna(subset=["domain", "label"]).reset_index(drop=True)

    # Normalize labels to lowercase; accept phishing / legitimate / suspected
    df["label"] = df["label"].str.strip().str.lower()
    valid_labels = {"phishing", "legitimate", "suspected"}
    invalid = ~df["label"].isin(valid_labels)
    if invalid.any():
        print(f"Warning: dropping {invalid.sum()} rows with unrecognised labels: "
              f"{df.loc[invalid, 'label'].unique().tolist()}")
        df = df[~invalid].reset_index(drop=True)

    print(f"Loaded {len(df)} rows. Label distribution:\n{df['label'].value_counts()}")
    return df


def featurize(df: pd.DataFrame) -> np.ndarray:
    """Extract feature vectors for all domains in the DataFrame."""
    print("Extracting features...")
    X = []
    for i, domain in enumerate(df["domain"]):
        if i % 500 == 0 and i > 0:
            print(f"  Processed {i}/{len(df)} domains...")
        try:
            X.append(extract_features_vector(str(domain)))
        except Exception as e:
            print(f"  Warning: failed to featurize '{domain}': {e}")
            X.append([0.0] * len(FEATURE_NAMES))
    print(f"  Done. {len(X)} feature vectors extracted.")
    return np.array(X)


def train_and_evaluate():
    """Full train/eval pipeline."""
    # 1. Load data
    df = load_dataset()

    # 2. Encode labels
    le = LabelEncoder()
    y = le.fit_transform(df["label"].str.lower())
    class_names = list(le.classes_)
    print(f"Classes: {class_names}")

    # 3. Feature extraction
    X = featurize(df)

    # 4. Train / Test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # 5. Handle class imbalance via class_weight
    class_counts = np.bincount(y_train)
    total = len(y_train)
    n_classes = len(class_counts)
    class_weight_dict = {
        i: total / (n_classes * count) for i, count in enumerate(class_counts) if count > 0
    }
    print(f"Class weights: {class_weight_dict}")

    # 6. Train RandomForest
    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=class_weight_dict,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print("Training complete.")

    # 7. Evaluate on test set
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=class_names, zero_division=0)}")

    # Feature importance
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    print("\nTop 10 Feature Importances:")
    for rank, idx in enumerate(sorted_idx[:10], 1):
        print(f"  {rank}. {FEATURE_NAMES[idx]}: {importances[idx]:.4f}")

    # 8. Save model, label encoder, and metrics
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"Label encoder saved to {LABEL_ENCODER_PATH}")

    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "feature_importances": {
            FEATURE_NAMES[i]: round(float(importances[i]), 4)
            for i in sorted_idx
        },
        "train_size": len(X_train),
        "test_size": len(X_test),
        "timestamp": datetime.utcnow().isoformat(),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {METRICS_PATH}")

    return model, le, metrics


if __name__ == "__main__":
    train_and_evaluate()
