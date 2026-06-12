"""
Inference Module.

Loads the persisted model and label encoder and exposes a simple
`predict` function used by both the API and the CLI.
"""

import os
import sys
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.features.feature_engineering import (
    FEATURE_NAMES,
    extract_features,
    extract_features_vector,
)

PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_PATH = os.path.join(PROCESSED_DIR, "model.joblib")
LABEL_ENCODER_PATH = os.path.join(PROCESSED_DIR, "label_encoder.joblib")

# Module-level cache
_model = None
_label_encoder = None


def load_model():
    """Load the model and label encoder from disk (cached)."""
    global _model, _label_encoder
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run `python -m src.models.train` first."
            )
        _model = joblib.load(MODEL_PATH)
        _label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return _model, _label_encoder


def predict_domain(domain: str) -> Dict:
    """
    Predict the class of a single domain.

    Returns
    -------
    dict with keys:
        - domain: str
        - label: str (Phishing / Legitimate / Suspected)
        - confidence: float
        - features: dict of extracted features
    """
    model, le = load_model()

    features_dict = extract_features(domain)
    feature_vector = [features_dict[name] for name in FEATURE_NAMES]

    X = np.array([feature_vector])
    probabilities = model.predict_proba(X)[0]
    predicted_class_idx = int(np.argmax(probabilities))
    label = le.inverse_transform([predicted_class_idx])[0]
    confidence = float(probabilities[predicted_class_idx])

    # ------------------------------------------------------------------
    # Post-processing escalation rules (domain-knowledge overrides)
    #
    # The RandomForest can confuse 'suspected' with 'phishing' because
    # many newly-registered domains (NRD training data) structurally
    # resemble phishing domains.  When MULTIPLE strong phishing signals
    # fire together, we escalate the prediction to 'phishing'.
    # ------------------------------------------------------------------
    classes = list(le.classes_)
    phishing_idx = classes.index("phishing") if "phishing" in classes else None

    f        = features_dict
    brand    = f.get("has_brand_substring",     0.0)
    kw_count = f.get("num_suspicious_keywords", 0.0)
    kw_any   = f.get("has_suspicious_keyword",  0.0)
    hi_tld   = f.get("tld_is_high_risk",        0.0)
    puny     = f.get("is_punycode",             0.0)
    homoglyph= f.get("has_homoglyph",           0.0)
    multi_tld= f.get("domain_has_multiple_tld_like_parts", 0.0)
    combo    = f.get("phishing_combo_score",    0.0)

    if label == "suspected":
        escalate = (
            # Classic CSE-impersonation on high-risk TLD: paypal-login-secure.tk
            (brand and kw_any and hi_tld)
            # Many suspicious keywords on any high-risk TLD
            or (kw_count >= 3 and hi_tld)
            # Fake multi-TLD domain: paypal.com.login.tk
            or (multi_tld and brand)
            # Composite score fired (brand × kw × hi_tld = 1)
            or combo >= 1.0
        )
        if escalate and phishing_idx is not None:
            label      = "phishing"
            confidence = float(probabilities[phishing_idx])

    elif label == "legitimate":
        # IDN / homoglyph brand-impersonation attacks are often classified
        # as legitimate (benign TLD, short domain, low entropy).
        # Override when the domain is clearly a spoofed brand.
        escalate_idn = (
            # Punycode brand impersonation: xn--paypal.com
            (puny and brand)
            # Homoglyph brand impersonation: рaypal.com (Cyrillic р)
            or (homoglyph and brand)
        )
        if escalate_idn and phishing_idx is not None:
            label      = "phishing"
            confidence = float(probabilities[phishing_idx])

    return {
        "domain": domain,
        "label": label,
        "confidence": round(confidence, 4),
        "features": {k: round(v, 4) if isinstance(v, float) else v for k, v in features_dict.items()},
    }


def predict_batch(domains: List[str]) -> List[Dict]:
    """Predict classes for a batch of domains."""
    return [predict_domain(d) for d in domains]
