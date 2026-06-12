# 🛡️ Phishing Domain Detection Pipeline

An AI/ML-powered pipeline for detecting and classifying phishing domains targeting Critical Sector Entities (CSEs) such as banks, government portals, and infrastructure services.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Dataset Preparation](#dataset-preparation)
- [Model Training](#model-training)
- [API Server](#api-server)
- [CLI Usage](#cli-usage)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Feature Engineering](#feature-engineering)
- [Design Decisions & Assumptions](#design-decisions--assumptions)
- [Docker Deployment](#docker-deployment)

---

## Overview

This system can:
- **Ingest** domain names from multiple public threat intelligence feeds
- **Extract** 29 engineered features from domain strings
- **Train & evaluate** a 3-class classifier (RandomForest)
- **Expose** real-time inference through a REST API (FastAPI)
- **Present** findings via a CLI tool and interactive dashboard

### Classification Labels

| Label | Description |
|-------|-------------|
| **Phishing** 🚨 | Confirmed phishing / malicious domains |
| **Suspected** ⚠️ | Newly-registered or suspicious domains |
| **Legitimate** ✅ | Known safe, high-reputation domains |

---

## Project Structure

```
AIML/
├── cli.py                              # CLI interface for predictions
├── requirements.txt                    # Python dependencies
├── Dockerfile                          # Docker container definition
├── docker-compose.yml                  # Docker Compose configuration
├── data/
│   ├── raw/
│   │   └── sample_dataset.csv          # Sample dataset (210 rows, 3 classes)
│   └── processed/
│       ├── model.joblib                # Trained model (generated)
│       ├── label_encoder.joblib        # Label encoder (generated)
│       └── metrics.json               # Evaluation metrics (generated)
├── scripts/
│   ├── download_data.py                # Download datasets from live feeds
│   └── build_model.py                  # End-to-end ML pipeline (local files)
├── src/
│   ├── features/
│   │   └── feature_engineering.py      # Feature extraction (shared)
│   ├── models/
│   │   ├── train.py                    # Model training & evaluation
│   │   └── inference.py               # Model inference (API & CLI)
│   └── api/
│       ├── app.py                      # FastAPI application entry point
│       ├── routes.py                   # API route definitions
│       ├── schemas.py                  # Pydantic request/response schemas
│       ├── database.py                 # SQLite database module
│       └── static/                     # Dashboard frontend (HTML/CSS/JS)
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/phishing-domain-detection.git
cd phishing-domain-detection

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

---

## Dataset Preparation

### Data Sources

| Source | File | Label | Coverage |
|--------|------|-------|----------|
| **PhishTank** | `verified_online.csv` | Phishing | ~64,000 URLs |
| **OpenPhish** | `*.openphish*.pdf` | Phishing | ~300 URLs |
| **Tranco Top 1M** | `tranco_YW9WG-1m.csv/top-1m.csv` | Legitimate | 1,000,000 domains |
| **DomainTools (synthetic NRD)** | Generated at runtime | Suspected | ~5,000 domains |

### Option A: Use the included sample dataset (Quick Start)
A sample dataset with **~210 rows** across 3 classes is included at `data/raw/sample_dataset.csv`. Skip to [Model Training](#model-training).

### Option B: Build from local data files (Recommended)

Place the following files in the project root, then run:

```bash
python scripts/build_model.py
python scripts/build_model.py --per-class 3000   # smaller dataset
python scripts/build_model.py --per-class 10000  # larger dataset
```

This script:
1. Reads `verified_online.csv` (PhishTank) → **Phishing**
2. Parses the OpenPhish PDF → **Phishing**
3. Reads `tranco_YW9WG-1m.csv/top-1m.csv` → **Legitimate**
4. Generates synthetic NRDs → **Suspected**
5. Balances classes, extracts features, trains, and evaluates the model

### Option C: Download from live feeds

```bash
python scripts/download_data.py                   # all sources, ~10,000 rows
python scripts/download_data.py --size 50000       # larger dataset
python scripts/download_data.py --source phishtank # single source
```

### Option D: Use your own dataset
Provide a CSV at `data/raw/dataset.csv` with columns:
- `domain` — the domain name
- `label` — one of: `phishing`, `legitimate`, `suspected`

---

## Model Training

```bash
# Using the build pipeline (recommended)
python scripts/build_model.py

# Or train on an existing dataset.csv
python -m src.models.train
```

This will:
1. Load/generate the dataset
2. Extract 29 features from each domain
3. Split into 80% train / 20% test (stratified)
4. Train a **RandomForestClassifier** (200 trees, class-weighted)
5. Evaluate and print metrics
6. Save the model to `data/processed/model.joblib`
7. Save metrics to `data/processed/metrics.json`

---

## API Server

```bash
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.
- Interactive docs (Swagger UI): `http://localhost:8000/docs`
- Dashboard: `http://localhost:8000/`

---

## CLI Usage

```bash
# Predict a single domain
python cli.py predict example-login.tk

# Predict multiple domains
python cli.py predict paypal-verify.com google.com suspicious-bank.xyz

# Predict with detailed features
python cli.py predict -v paypal-login-secure.tk

# Predict domains from a file
python cli.py predict-file domains.txt

# Show model evaluation metrics
python cli.py metrics
```

---

## API Documentation

### `POST /api/predict`
Classify a single domain.

**Request:**
```json
{
  "domain": "paypal-login-secure.tk"
}
```

**Response:**
```json
{
  "domain": "paypal-login-secure.tk",
  "label": "phishing",
  "confidence": 0.517,
  "features": {
    "domain_length": 22.0,
    "entropy": 3.9161,
    "tld_is_high_risk": 1.0,
    "has_brand_substring": 1.0,
    "has_suspicious_keyword": 1.0,
    "..."
  }
}
```

### `POST /api/predict/batch`
Classify multiple domains (max 100).

**Request:**
```json
{
  "domains": ["google.com", "paypal-login-secure.tk", "smart-hub.online"]
}
```

**Response:**
```json
{
  "predictions": [
    {"domain": "google.com", "label": "legitimate", "confidence": 0.6899},
    {"domain": "paypal-login-secure.tk", "label": "phishing", "confidence": 0.517},
    {"domain": "smart-hub.online", "label": "suspected", "confidence": 0.9549}
  ],
  "count": 3
}
```

### `GET /api/stats`
Returns aggregate statistics from all predictions made.

```json
{
  "total_domains_analysed": 150,
  "label_distribution": {
    "phishing": 80,
    "legitimate": 60,
    "suspected": 10
  },
  "top_risky_tlds": [
    {"tld": "tk", "count": 25},
    {"tld": "ml", "count": 15}
  ]
}
```

---

## Model Performance

### Latest Results (15,000 rows — balanced 3-class)

| Metric    | Score  |
|-----------|--------|
| **Accuracy**  | **0.8957** |
| **Precision** | 0.9015 |
| **Recall**    | 0.8957 |
| **F1-Score**  | **0.8965** |

**Per-class breakdown (test set, 3,000 rows):**

| Class       | Precision | Recall | F1-Score | Support |
|-------------|-----------|--------|----------|---------|
| Legitimate  | 0.83      | 0.91   | 0.87     | 1,000   |
| Phishing    | 0.98      | 0.86   | 0.92     | 1,000   |
| Suspected   | 0.89      | 0.92   | 0.90     | 1,000   |

**Confusion Matrix:**

|            | Pred. Legitimate | Pred. Phishing | Pred. Suspected |
|------------|:---:|:---:|:---:|
| **Legitimate** | 910 | 9 | 81 |
| **Phishing** | 107 | 860 | 33 |
| **Suspected** | 78 | 5 | 917 |

**Top 10 Feature Importances:**

| Rank | Feature                    | Importance |
|------|----------------------------|:---:|
| 1    | `tld_is_high_risk`         | 0.1478 |
| 2    | `longest_subdomain_length` | 0.1125 |
| 3    | `avg_subdomain_length`     | 0.1028 |
| 4    | `num_subdomains`           | 0.1009 |
| 5    | `subdomain_depth`          | 0.0959 |
| 6    | `num_unicode_categories`   | 0.0775 |
| 7    | `domain_length`            | 0.0732 |
| 8    | `entropy`                  | 0.0622 |
| 9    | `num_hyphens`              | 0.0432 |
| 10   | `consonant_ratio`          | 0.0418 |

---

## Feature Engineering

29 features are extracted across 5 categories:

### 1. URL / Domain Structure Features (12)
| Feature | Description |
|---------|-------------|
| `domain_length` | Total length of the domain string |
| `num_subdomains` | Number of subdomain levels |
| `subdomain_depth` | Depth of subdomain hierarchy |
| `num_hyphens` | Count of hyphens in the domain |
| `num_digits` | Count of digits in the domain |
| `num_special_chars` | Count of special characters (excl. `.` and `-`) |
| `digit_ratio` | Ratio of digits to alphanumeric characters |
| `entropy` | Shannon entropy of the domain string |
| `is_ip_address` | Whether the domain is an IP address |
| `tld_is_high_risk` | Whether the TLD is known to be high-risk |
| `tld_is_cctld` | Whether the TLD is a country-code TLD |
| `has_www_prefix` | Whether the domain starts with `www.` |

### 2. Lexical Similarity Features (5)
| Feature | Description |
|---------|-------------|
| `min_edit_distance_to_brand` | Minimum Levenshtein distance to known CSE brands |
| `has_brand_substring` | Whether a known brand name appears as a substring |
| `num_suspicious_keywords` | Count of phishing keywords (login, secure, verify...) |
| `has_suspicious_keyword` | Boolean: any suspicious keyword present |
| `domain_has_multiple_tld_like_parts` | Detects domains like `paypal.com.login.tk` |

### 3. IDN Features (5)
| Feature | Description |
|---------|-------------|
| `is_punycode` | Detects `xn--` prefix (Internationalized Domain Name) |
| `has_homoglyph` | Whether domain contains homoglyph characters |
| `num_homoglyphs` | Count of homoglyph characters |
| `num_unicode_categories` | Number of distinct Unicode categories |
| `has_mixed_scripts` | Detects mixed-script domains (e.g., Latin + Cyrillic) |

### 4. Additional Structural Features (4)
| Feature | Description |
|---------|-------------|
| `uses_tunnelling_service` | Detects Ngrok, Vercel, Netlify, etc. |
| `longest_subdomain_length` | Length of the longest subdomain part |
| `avg_subdomain_length` | Average length of subdomain parts |
| `consonant_ratio` | Ratio of consonants to alphabetic characters |

### 5. Composite Interaction Features (3)
| Feature | Description |
|---------|-------------|
| `brand_x_suspicious_kw` | `has_brand_substring × num_suspicious_keywords` |
| `brand_x_high_risk_tld` | `has_brand_substring × tld_is_high_risk` |
| `phishing_combo_score` | `brand × suspicious_kw × high_risk_tld` |

---

## Design Decisions & Assumptions

1. **RandomForestClassifier** was chosen for its robustness, interpretability, and strong performance on tabular data with mixed feature types.
2. **Class imbalance** is handled using the `class_weight` parameter (inverse frequency weighting).
3. **Feature engineering is shared** between training and inference (`src/features/feature_engineering.py`) — prevents feature skew.
4. **Post-processing escalation rules** override model predictions when multiple strong phishing signals co-occur (e.g., brand impersonation + suspicious keywords + high-risk TLD).
5. **SQLite** is used for persistence to avoid requiring external database services.
6. **No raw domain strings** are fed to the model — all predictions are based on the 29 engineered features.
7. **Synthetic NRDs** are generated as a fallback when real DomainTools/WhoisDS feeds are unavailable.

---

## Docker Deployment

```bash
# Build and run
docker-compose up --build

# The API will be available at http://localhost:8000
```

---

## License
MIT
