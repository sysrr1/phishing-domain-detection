"""
build_model.py — End-to-end ML pipeline for Phishing Domain Detection.

Data sources (all local):
  1. verified_online.csv                → Phishing   (PhishTank)
  2. *.openphish*.pdf                   → Phishing   (OpenPhish, parsed from PDF)
  3. tranco_YW9WG-1m.csv/top-1m.csv     → Legitimate (Tranco Top-1M)
  4. Synthetic NRD generation            → Suspected  (DomainTools-style NRDs)

Pipeline:
  • Load & parse each source
  • Balance classes to ~5 000 per class
  • Extract 29 domain features
  • Train a RandomForestClassifier (200 trees, class-weighted)
  • Evaluate with accuracy, precision, recall, F1, confusion matrix
  • Save model, label encoder, metrics, and dataset to data/

Usage:
    python scripts/build_model.py
    python scripts/build_model.py --per-class 3000
"""

import argparse
import json
import math
import os
import random
import re
import string
import sys
import urllib.parse
import warnings
from collections import Counter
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

# Force UTF-8 on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Add project root so we can import feature engineering
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.features.feature_engineering import (
    FEATURE_NAMES,
    extract_features_vector,
)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def _url_to_domain(raw_url: str) -> str:
    """Extract clean domain from a URL string."""
    raw_url = raw_url.strip()
    if not raw_url:
        return ""
    try:
        parsed = urllib.parse.urlparse(
            raw_url if raw_url.startswith("http") else "http://" + raw_url
        )
        netloc = parsed.netloc.split(":")[0].lower()
        # Strip www. prefix
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc if "." in netloc and len(netloc) > 3 else ""
    except Exception:
        return ""


def load_phishtank() -> pd.DataFrame:
    """Load PhishTank verified_online.csv → label: phishing."""
    path = os.path.join(PROJECT_ROOT, "verified_online.csv")
    if not os.path.exists(path):
        print("[PhishTank] ✗ verified_online.csv not found — skipping.")
        return pd.DataFrame(columns=["domain", "label"])

    print(f"[PhishTank] Loading {path} ...")
    df_raw = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")

    # Find URL column
    url_col = next(
        (c for c in ("url", "phish_url") if c in df_raw.columns),
        df_raw.columns[0],
    )

    domains = []
    for raw_url in df_raw[url_col].dropna():
        d = _url_to_domain(str(raw_url))
        if d:
            domains.append(d)

    df = pd.DataFrame({"domain": domains, "label": "phishing"})
    df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
    print(f"[PhishTank] ✓ {len(df)} unique phishing domains loaded.")
    return df


def load_openphish_pdf() -> pd.DataFrame:
    """Load OpenPhish PDF → label: phishing."""
    pdf_name = "raw.githubusercontent.com_openphish_public_feed_refs_heads_main_feed.txt.pdf"
    path = os.path.join(PROJECT_ROOT, pdf_name)
    if not os.path.exists(path):
        print("[OpenPhish] ✗ PDF not found — skipping.")
        return pd.DataFrame(columns=["domain", "label"])

    print(f"[OpenPhish] Parsing PDF {pdf_name} ...")
    from pypdf import PdfReader

    reader = PdfReader(path)
    full_text = "\n".join(p.extract_text() or "" for p in reader.pages)

    # Extract URLs via regex
    url_pattern = re.compile(r"(?:https?://)?(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,63}(?:/[^\s]*)?")
    domains = set()
    for match in url_pattern.findall(full_text):
        d = _url_to_domain(match)
        if d:
            domains.add(d)

    df = pd.DataFrame({"domain": list(domains), "label": "phishing"})
    df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
    print(f"[OpenPhish] ✓ {len(df)} unique phishing domains from PDF.")
    return df


def load_tranco() -> pd.DataFrame:
    """Load Tranco top-1m.csv → label: legitimate."""
    path = os.path.join(PROJECT_ROOT, "tranco_YW9WG-1m.csv", "top-1m.csv")
    if not os.path.exists(path):
        print("[Tranco] ✗ top-1m.csv not found — skipping.")
        return pd.DataFrame(columns=["domain", "label"])

    print(f"[Tranco] Loading {path} ...")
    df_raw = pd.read_csv(path, names=["rank", "domain"], header=None)
    df = df_raw[["domain"]].copy()
    df["label"] = "legitimate"
    df["domain"] = df["domain"].str.strip().str.lower()
    df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
    print(f"[Tranco] ✓ {len(df)} legitimate domains available.")
    return df


def generate_suspected_nrd(n: int = 5000) -> pd.DataFrame:
    """
    Generate synthetic newly-registered domains (NRDs) to represent
    the 'DomainTools Suspected' class.

    These mimic the structural patterns of freshly registered domains:
    short random strings, generic TLDs, numeric suffixes, hyphen-heavy names.
    """
    print(f"[NRD/Suspected] Generating {n} synthetic newly-registered domains ...")
    rng = random.Random(42)

    risky_tlds = [
        "xyz", "top", "online", "site", "club", "info", "buzz", "icu",
        "work", "click", "link", "shop", "store", "app", "dev", "tech",
        "live", "pro", "one", "sbs", "rest", "monster", "lol",
    ]
    prefixes = [
        "my", "get", "new", "fast", "best", "pro", "free", "quick",
        "smart", "easy", "safe", "hot", "cool", "top", "go", "try",
        "super", "mega", "ultra", "next", "real", "web", "net",
    ]
    nouns = [
        "service", "portal", "hub", "zone", "space", "place", "base",
        "point", "spot", "page", "center", "site", "web", "net", "lab",
        "desk", "link", "node", "box", "bay", "pad", "home", "app",
        "cloud", "data", "core", "edge", "stack", "flow", "wave",
    ]

    domains = set()
    patterns = ["prefix-noun", "noun-num", "random-alpha", "prefix-num-noun",
                "random-hyphen", "double-noun"]

    while len(domains) < n:
        pattern = rng.choice(patterns)
        if pattern == "prefix-noun":
            d = f"{rng.choice(prefixes)}-{rng.choice(nouns)}"
        elif pattern == "noun-num":
            d = f"{rng.choice(nouns)}{rng.randint(10, 9999)}"
        elif pattern == "random-alpha":
            length = rng.randint(6, 14)
            d = "".join(rng.choices(string.ascii_lowercase + string.digits, k=length))
        elif pattern == "prefix-num-noun":
            d = f"{rng.choice(prefixes)}{rng.randint(1, 99)}-{rng.choice(nouns)}"
        elif pattern == "random-hyphen":
            parts = [
                "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 6)))
                for _ in range(rng.randint(2, 4))
            ]
            d = "-".join(parts)
        else:  # double-noun
            d = f"{rng.choice(nouns)}{rng.choice(nouns)}"

        tld = rng.choice(risky_tlds)
        domains.add(f"{d}.{tld}")

    df = pd.DataFrame({"domain": list(domains), "label": "suspected"})
    print(f"[NRD/Suspected] ✓ {len(df)} synthetic suspected domains generated.")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

def featurize(df: pd.DataFrame) -> np.ndarray:
    """Extract feature vectors for every domain in the DataFrame."""
    print(f"\n[Features] Extracting {len(FEATURE_NAMES)} features from {len(df)} domains ...")
    X = []
    errors = 0
    for i, domain in enumerate(df["domain"]):
        if (i + 1) % 2000 == 0:
            print(f"  ... processed {i + 1}/{len(df)} domains")
        try:
            X.append(extract_features_vector(str(domain)))
        except Exception:
            X.append([0.0] * len(FEATURE_NAMES))
            errors += 1
    if errors:
        print(f"  ⚠ {errors} domains failed feature extraction (zeroed out).")
    print(f"[Features] ✓ Done — {len(X)} feature vectors ({len(FEATURE_NAMES)} dims each).")
    return np.array(X, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — MODEL TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def train_model(X: np.ndarray, y: np.ndarray, le: LabelEncoder):
    """Train RandomForest, evaluate, and save artifacts."""
    class_names = list(le.classes_)
    print(f"\n{'=' * 60}")
    print("MODEL TRAINING")
    print(f"{'=' * 60}")
    print(f"Classes: {class_names}")
    print(f"Total samples: {len(y)}")
    for cls_name in class_names:
        cls_idx = le.transform([cls_name])[0]
        print(f"  {cls_name}: {(y == cls_idx).sum()}")

    # 80/20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

    # Class weights for imbalance
    class_counts = np.bincount(y_train)
    total = len(y_train)
    n_classes = len(class_counts)
    class_weight_dict = {
        i: total / (n_classes * count)
        for i, count in enumerate(class_counts) if count > 0
    }
    print(f"Class weights: { {class_names[i]: round(w, 3) for i, w in class_weight_dict.items()} }")

    # Train
    print("\nTraining RandomForestClassifier (200 trees, max_depth=20) ...")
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
    print("✓ Training complete.")

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'=' * 60}")
    print("MODEL EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n"
          f"{classification_report(y_test, y_pred, target_names=class_names, zero_division=0)}")

    # Feature importances
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    print("Top 10 Feature Importances:")
    for rank, idx in enumerate(sorted_idx[:10], 1):
        print(f"  {rank}. {FEATURE_NAMES[idx]}: {importances[idx]:.4f}")

    # ---- Save artifacts ----
    model_path = os.path.join(PROCESSED_DIR, "model.joblib")
    le_path = os.path.join(PROCESSED_DIR, "label_encoder.joblib")
    metrics_path = os.path.join(PROCESSED_DIR, "metrics.json")

    joblib.dump(model, model_path)
    print(f"\n✓ Model saved to {model_path}")

    joblib.dump(le, le_path)
    print(f"✓ Label encoder saved to {le_path}")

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
        "n_features": len(FEATURE_NAMES),
        "timestamp": datetime.utcnow().isoformat(),
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Metrics saved to {metrics_path}")

    return model, metrics


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main(per_class: int = 5000):
    print("╔════════════════════════════════════════════════════════════╗")
    print("║   Phishing Domain Detection — Full ML Pipeline           ║")
    print("╚════════════════════════════════════════════════════════════╝\n")

    # --- Load all sources ---
    phish_pt = load_phishtank()
    phish_op = load_openphish_pdf()
    legit_df = load_tranco()
    suspected_df = generate_suspected_nrd(n=per_class)

    # --- Merge phishing sources (PhishTank + OpenPhish) ---
    phish_df = pd.concat([phish_pt, phish_op], ignore_index=True)
    phish_df = phish_df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
    print(f"\n[Merged] Total unique phishing domains: {len(phish_df)}")

    # --- Summary ---
    print(f"\n{'─' * 50}")
    print(f"Available data:")
    print(f"  Phishing   : {len(phish_df):>8}")
    print(f"  Legitimate : {len(legit_df):>8}")
    print(f"  Suspected  : {len(suspected_df):>8}")
    print(f"{'─' * 50}")

    # --- Balance: sample per_class from each class ---
    def _sample(frame: pd.DataFrame, n: int) -> pd.DataFrame:
        if len(frame) == 0:
            return frame
        if len(frame) >= n:
            return frame.sample(n=n, random_state=42)
        else:
            return frame.sample(n=n, random_state=42, replace=True)

    phish_sample = _sample(phish_df, per_class)
    legit_sample = _sample(legit_df, per_class)
    suspected_sample = _sample(suspected_df, per_class)

    df = pd.concat([phish_sample, legit_sample, suspected_sample], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
    df["domain"] = df["domain"].str.strip().str.lower()
    df = df.dropna(subset=["domain", "label"]).drop_duplicates(subset=["domain"])

    print(f"\nFinal dataset: {len(df)} rows")
    print(df["label"].value_counts().to_string())

    # --- Save dataset ---
    dataset_path = os.path.join(DATA_DIR, "dataset.csv")
    df.to_csv(dataset_path, index=False)
    print(f"\n✓ Dataset saved to {dataset_path}")

    # Also save a small sample for the repo
    sample_frames = []
    for lbl in df["label"].unique():
        subset = df[df["label"] == lbl]
        sample_frames.append(subset.head(min(70, len(subset))))
    sample_df = pd.concat(sample_frames).sample(frac=1, random_state=42).reset_index(drop=True)
    sample_path = os.path.join(DATA_DIR, "sample_dataset.csv")
    sample_df.to_csv(sample_path, index=False)
    print(f"✓ Sample dataset saved to {sample_path}")

    # --- Feature extraction ---
    X = featurize(df)

    # --- Encode labels ---
    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)

    # --- Train & evaluate ---
    model, metrics = train_model(X, y, le)

    print(f"\n{'═' * 60}")
    print("PIPELINE COMPLETE")
    print(f"{'═' * 60}")
    print(f"  Dataset    : {dataset_path}")
    print(f"  Model      : {os.path.join(PROCESSED_DIR, 'model.joblib')}")
    print(f"  Metrics    : {os.path.join(PROCESSED_DIR, 'metrics.json')}")
    print(f"  Accuracy   : {metrics['accuracy']:.4f}")
    print(f"  F1-Score   : {metrics['f1_score']:.4f}")

    return model, le, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the phishing detection ML model.")
    parser.add_argument(
        "--per-class",
        type=int,
        default=5000,
        help="Number of samples per class (default: 5000, total ≈ 15 000).",
    )
    args = parser.parse_args()
    main(per_class=args.per_class)
