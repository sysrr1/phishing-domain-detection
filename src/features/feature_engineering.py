"""
Feature Engineering Module for Phishing Domain Detection.

Extracts features from domain names across four categories:
1. URL/Domain Structure Features
2. Lexical Similarity Features
3. Registration & DNS Features (stub — uses heuristic proxies)
4. Internationalized Domain Name (IDN) Features

This module is shared between the training pipeline and the inference API
to guarantee feature parity.
"""

import math
import re
import string
import unicodedata
from collections import Counter
from typing import Dict, List, Optional

import tldextract

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Known brand names used by CSEs (Critical Sector Entities)
CSE_BRANDS: List[str] = [
    "paypal", "apple", "google", "microsoft", "amazon", "netflix", "facebook",
    "instagram", "whatsapp", "chase", "wells fargo", "bankofamerica", "citibank",
    "hsbc", "icici", "sbi", "hdfc", "axis", "barclays", "irs", "gov", "usps",
    "fedex", "dhl", "dropbox", "linkedin", "twitter", "outlook", "office365",
    "onedrive", "icloud", "blockchain", "coinbase", "binance",
]

# Suspicious keywords commonly found in phishing domains
SUSPICIOUS_KEYWORDS: List[str] = [
    "login", "signin", "sign-in", "log-in", "verify", "verification",
    "secure", "security", "account", "update", "confirm", "banking",
    "password", "credential", "authenticate", "wallet", "suspend",
    "unlock", "alert", "notification", "urgent", "limited", "free",
    "reward", "prize", "winner", "offer", "bonus", "gift",
    "support", "helpdesk", "service", "customer",
]

# High-risk TLDs frequently abused for phishing
HIGH_RISK_TLDS: List[str] = [
    "tk", "ml", "ga", "cf", "gq",   # Freenom free TLDs
    "xyz", "top", "club", "online", "site", "info", "buzz", "icu",
    "cam", "rest", "surf", "monster", "lol", "sbs",
    "work", "click", "link", "loan", "racing",
]

# Country-code TLDs (not necessarily risky but useful as a feature)
CCTLD_LIST: List[str] = [
    "uk", "us", "de", "fr", "jp", "cn", "ru", "in", "br", "au",
    "ca", "it", "es", "nl", "se", "no", "fi", "dk", "pl", "kr",
]

# Characters that visually resemble ASCII letters (homoglyphs)
# Mapping: confusable unicode character -> ASCII lookalike
HOMOGLYPH_MAP: Dict[str, str] = {
    "\u0430": "a",  # Cyrillic а
    "\u0435": "e",  # Cyrillic е
    "\u043e": "o",  # Cyrillic о
    "\u0440": "p",  # Cyrillic р
    "\u0441": "c",  # Cyrillic с
    "\u0443": "y",  # Cyrillic у
    "\u0445": "x",  # Cyrillic х
    "\u0456": "i",  # Cyrillic і
    "\u0501": "d",  # Cyrillic ԁ
    "\u050d": "n",  # (example)
    "\u03bf": "o",  # Greek ο
    "\u03b1": "a",  # Greek α
    "\u03b5": "e",  # Greek ε
    "\u0261": "g",  # Latin ɡ
    "\u026a": "i",  # Latin ɪ
    "\u1d00": "a",  # Latin small capital A
    "\u1d04": "c",  # Latin small capital C
}

# Tunnelling / free hosting services
TUNNELLING_SERVICES: List[str] = [
    "ngrok", "vercel", "netlify", "herokuapp", "firebaseapp",
    "web.app", "pages.dev", "workers.dev", "trycloudflare",
    "loca.lt", "serveo.net",
]

# ---------------------------------------------------------------------------
# Feature names — ordered list used during training & inference
# ---------------------------------------------------------------------------

FEATURE_NAMES: List[str] = [
    # Domain structure (12)
    "domain_length",
    "num_subdomains",
    "subdomain_depth",
    "num_hyphens",
    "num_digits",
    "num_special_chars",
    "digit_ratio",
    "entropy",
    "is_ip_address",
    "tld_is_high_risk",
    "tld_is_cctld",
    "has_www_prefix",
    # Lexical similarity (5)
    "min_edit_distance_to_brand",
    "has_brand_substring",
    "num_suspicious_keywords",
    "has_suspicious_keyword",
    "domain_has_multiple_tld_like_parts",
    # IDN features (5)
    "is_punycode",
    "has_homoglyph",
    "num_homoglyphs",
    "num_unicode_categories",
    "has_mixed_scripts",
    # Tunnelling / free hosting (1)
    "uses_tunnelling_service",
    # Additional structural (3)
    "longest_subdomain_length",
    "avg_subdomain_length",
    "consonant_ratio",
    # Composite phishing-signal interaction features (3)
    # These capture co-occurrence of multiple signals that individually
    # are present in both phishing AND suspected (NRD) domains, but
    # when combined are highly specific to phishing.
    "brand_x_suspicious_kw",        # has_brand_substring * num_suspicious_keywords
    "brand_x_high_risk_tld",        # has_brand_substring * tld_is_high_risk
    "phishing_combo_score",         # brand * suspicious_kw * high_risk_tld
]

NUM_FEATURES = len(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def _shannon_entropy(s: str) -> float:
    """Compute Shannon entropy of string *s*."""
    if not s:
        return 0.0
    freq = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def _levenshtein(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


def _is_ip_address(domain: str) -> bool:
    """Check if the domain is an IP address (v4)."""
    parts = domain.split(".")
    if len(parts) == 4:
        return all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)
    return False


def _count_homoglyphs(domain: str) -> int:
    """Count the number of homoglyph characters in the domain."""
    return sum(1 for ch in domain if ch in HOMOGLYPH_MAP)


def _has_mixed_scripts(domain: str) -> bool:
    """Detect if domain uses characters from more than one Unicode script."""
    scripts = set()
    for ch in domain:
        if ch in (".", "-", " "):
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("L"):  # Letter categories
            try:
                name = unicodedata.name(ch, "")
                script = name.split(" ")[0]
                scripts.add(script)
            except ValueError:
                pass
    return len(scripts) > 1


def _unicode_category_count(domain: str) -> int:
    """Count the number of distinct Unicode general categories in the domain."""
    categories = set()
    for ch in domain:
        categories.add(unicodedata.category(ch))
    return len(categories)


def _consonant_ratio(s: str) -> float:
    """Ratio of consonants to total alpha characters."""
    vowels = set("aeiouAEIOU")
    alpha = [ch for ch in s if ch.isalpha()]
    if not alpha:
        return 0.0
    consonants = [ch for ch in alpha if ch not in vowels]
    return len(consonants) / len(alpha)


# ---------------------------------------------------------------------------
# Main Feature Extraction
# ---------------------------------------------------------------------------

def extract_features(domain: str) -> Dict[str, float]:
    """
    Extract all features from a single domain string.

    Parameters
    ----------
    domain : str
        The domain name (e.g., "login-paypal.secure-update.tk").

    Returns
    -------
    dict
        A dictionary mapping feature name -> numeric value.
    """
    # Normalise
    domain = domain.strip().lower()

    # Use tldextract for robust parsing
    extracted = tldextract.extract(domain)
    # Compatible with both old and new tldextract versions
    if hasattr(extracted, 'top_domain_under_public_suffix'):
        registered_domain = extracted.top_domain_under_public_suffix
    else:
        registered_domain = extracted.registered_domain  # e.g. "example.com"
    subdomain = extracted.subdomain  # e.g. "www.mail"
    suffix = extracted.suffix  # e.g. "com", "co.uk"
    domain_name = extracted.domain  # e.g. "example"

    # Subdomain parts
    subdomain_parts = [p for p in subdomain.split(".") if p] if subdomain else []

    features: Dict[str, float] = {}

    # ---- Domain Structure Features ----
    features["domain_length"] = float(len(domain))
    features["num_subdomains"] = float(len(subdomain_parts))
    features["subdomain_depth"] = float(len(subdomain_parts))
    features["num_hyphens"] = float(domain.count("-"))
    features["num_digits"] = float(sum(ch.isdigit() for ch in domain))
    features["num_special_chars"] = float(
        sum(ch in string.punctuation and ch not in (".", "-") for ch in domain)
    )
    alpha_num = sum(ch.isalnum() for ch in domain)
    features["digit_ratio"] = (
        features["num_digits"] / alpha_num if alpha_num > 0 else 0.0
    )
    features["entropy"] = _shannon_entropy(domain.replace(".", ""))
    features["is_ip_address"] = float(_is_ip_address(domain))
    features["tld_is_high_risk"] = float(suffix in HIGH_RISK_TLDS)
    features["tld_is_cctld"] = float(suffix in CCTLD_LIST)
    features["has_www_prefix"] = float(domain.startswith("www."))

    # ---- Lexical Similarity Features ----
    # Minimum Levenshtein distance to any known brand
    min_dist = float("inf")
    has_brand = False
    for brand in CSE_BRANDS:
        dist = _levenshtein(domain_name, brand)
        if dist < min_dist:
            min_dist = dist
        if brand in domain:
            has_brand = True
    features["min_edit_distance_to_brand"] = float(min_dist) if min_dist != float("inf") else 99.0
    features["has_brand_substring"] = float(has_brand)

    kw_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in domain)
    features["num_suspicious_keywords"] = float(kw_count)
    features["has_suspicious_keyword"] = float(kw_count > 0)

    # e.g. "paypal.com.login.tk" — multiple dots resembling TLDs
    dot_parts = domain.split(".")
    tld_like = sum(1 for p in dot_parts if p in HIGH_RISK_TLDS or p in CCTLD_LIST or p in ("com", "org", "net", "edu", "gov"))
    features["domain_has_multiple_tld_like_parts"] = float(tld_like > 1)

    # ---- IDN Features ----
    features["is_punycode"] = float("xn--" in domain)
    n_homo = _count_homoglyphs(domain)
    features["has_homoglyph"] = float(n_homo > 0)
    features["num_homoglyphs"] = float(n_homo)
    features["num_unicode_categories"] = float(_unicode_category_count(domain))
    features["has_mixed_scripts"] = float(_has_mixed_scripts(domain))

    # ---- Tunnelling / Free Hosting ----
    features["uses_tunnelling_service"] = float(
        any(ts in domain for ts in TUNNELLING_SERVICES)
    )

    # ---- Additional Structural ----
    if subdomain_parts:
        features["longest_subdomain_length"] = float(max(len(p) for p in subdomain_parts))
        features["avg_subdomain_length"] = float(
            sum(len(p) for p in subdomain_parts) / len(subdomain_parts)
        )
    else:
        features["longest_subdomain_length"] = 0.0
        features["avg_subdomain_length"] = 0.0

    features["consonant_ratio"] = _consonant_ratio(domain.replace(".", ""))

    # ---- Composite Phishing-Signal Interaction Features ----
    # Explicitly encode the co-occurrence of signals that are individually
    # ambiguous but together are highly discriminative for phishing.
    _brand  = features["has_brand_substring"]
    _kw     = features["num_suspicious_keywords"]
    _hi_tld = features["tld_is_high_risk"]
    features["brand_x_suspicious_kw"]  = float(_brand * _kw)
    features["brand_x_high_risk_tld"]  = float(_brand * _hi_tld)
    features["phishing_combo_score"]   = float(_brand * min(_kw, 1.0) * _hi_tld)

    return features


def extract_features_vector(domain: str) -> List[float]:
    """Return features as an ordered list matching FEATURE_NAMES."""
    feat_dict = extract_features(domain)
    return [feat_dict[name] for name in FEATURE_NAMES]


def extract_features_batch(domains: List[str]) -> List[List[float]]:
    """Extract features for a list of domains."""
    return [extract_features_vector(d) for d in domains]
