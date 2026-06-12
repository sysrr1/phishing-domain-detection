"""
Dataset Download Script -- Phishing Domain Detection Pipeline.

Fetches domains from seven publicly available sources:
  --- Phishing (no registration required) ---
  1. PhishTank          -- http://data.phishtank.com/data/online-valid.csv  (API key optional)
  2. OpenPhish          -- https://openphish.com/feed.txt
  3. URLhaus (abuse.ch) -- https://urlhaus.abuse.ch/downloads/csv_recent/
  4. PhishStats         -- https://phishstats.info/phish_score.csv
  5. Phishing.Database  -- https://github.com/mitchellkrogza/Phishing.Domain.Database
  --- Legitimate ---
  6. Tranco Top 1M      -- https://tranco-list.eu/
  --- Suspected (Newly-Registered Domains) ---
  7. WhoisDS NRD        -- https://www.whoisds.com/ (synthetic fallback)

Usage:
    python scripts/download_data.py                    # all sources, 10 000-row dataset
    python scripts/download_data.py --source phishtank
    python scripts/download_data.py --source openphish
    python scripts/download_data.py --source urlhaus
    python scripts/download_data.py --source phishstats
    python scripts/download_data.py --source phishdb
    python scripts/download_data.py --source tranco
    python scripts/download_data.py --source nrd
    python scripts/download_data.py --size 2000        # adjust target dataset size
"""

import argparse
import io
import os
import sys
import urllib.parse
import zipfile
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

# Force UTF-8 output on Windows so special characters don't crash cp1252
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass  # Python < 3.7

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared HTTP session
# ---------------------------------------------------------------------------
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (compatible; PhishingDetectionPipeline/1.0; "
        "+https://github.com/yourorg/aiml-phishing)"
    )
})
REQUEST_TIMEOUT = 30  # seconds


# ---------------------------------------------------------------------------
# 1. PhishTank
# ---------------------------------------------------------------------------
PHISHTANK_BASE = "http://data.phishtank.com/data"
# Optional API key: set PHISHTANK_API_KEY env var to avoid 429 errors
PHISHTANK_API_KEY = os.environ.get("PHISHTANK_API_KEY", "")


def download_phishtank() -> pd.DataFrame:
    """
    Download PhishTank's online-valid.csv.
    Unauthenticated access may be throttled (HTTP 429).
    Set PHISHTANK_API_KEY env var with your free account key to avoid this.
    """
    local_path = os.path.join(PROJECT_ROOT, "verified_online.csv")
    if os.path.exists(local_path):
        print(f"[PhishTank] Found local file {local_path}. Loading...")
        try:
            df_raw = pd.read_csv(local_path)
            # Locate URL column
            url_col = next((c for c in ("url", "phish_url") if c in df_raw.columns),
                           df_raw.columns[0])

            domains = []
            for raw_url in df_raw[url_col].dropna():
                try:
                    parsed = urllib.parse.urlparse(
                        raw_url if raw_url.startswith("http") else "http://" + raw_url
                    )
                    netloc = parsed.netloc.split(":")[0]
                    if netloc:
                        domains.append(netloc.lower().lstrip("www."))
                except Exception:
                    pass

            df = pd.DataFrame({"domain": domains, "label": "phishing"})
            df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
            print(f"[PhishTank] [OK] {len(df)} phishing domains loaded from local file.")
            return df
        except Exception as e:
            print(f"[PhishTank] Error loading local file: {e}. Falling back to download...")

    print("[PhishTank] Downloading online-valid.csv ...")
    if PHISHTANK_API_KEY:
        url = f"{PHISHTANK_BASE}/{PHISHTANK_API_KEY}/online-valid.csv"
    else:
        url = f"{PHISHTANK_BASE}/online-valid.csv"

    try:
        response = SESSION.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()

        from io import StringIO
        df_raw = pd.read_csv(StringIO(response.text))

        # Locate URL column
        url_col = next((c for c in ("url", "phish_url") if c in df_raw.columns),
                       df_raw.columns[0])

        domains = []
        for raw_url in df_raw[url_col].dropna():
            try:
                parsed = urllib.parse.urlparse(
                    raw_url if raw_url.startswith("http") else "http://" + raw_url
                )
                netloc = parsed.netloc.split(":")[0]
                if netloc:
                    domains.append(netloc.lower().lstrip("www."))
            except Exception:
                pass

        df = pd.DataFrame({"domain": domains, "label": "phishing"})
        df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
        print(f"[PhishTank] [OK] {len(df)} phishing domains downloaded.")
        return df

    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        print(f"[PhishTank] HTTP error {code}: {e}")
        if code == 429:
            print("[PhishTank] Tip: Set PHISHTANK_API_KEY env var (free registration at phishtank.org).")
    except requests.exceptions.ConnectionError:
        print("[PhishTank] Connection failed -- PhishTank may be unavailable.")
    except Exception as e:
        print(f"[PhishTank] Unexpected error: {e}")

    return pd.DataFrame(columns=["domain", "label"])


# ---------------------------------------------------------------------------
# 2. OpenPhish
# ---------------------------------------------------------------------------
OPENPHISH_URL = "https://openphish.com/feed.txt"


def download_openphish() -> pd.DataFrame:
    """Download the OpenPhish free community feed (plain-text URL list)."""
    local_pdf = os.path.join(PROJECT_ROOT, "raw.githubusercontent.com_openphish_public_feed_refs_heads_main_feed.txt.pdf")
    if os.path.exists(local_pdf):
        print(f"[OpenPhish] Found local PDF feed {local_pdf}. Parsing with pypdf...")
        try:
            import pypdf
            import re

            reader = pypdf.PdfReader(local_pdf)
            text_content = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_content.append(text)

            full_text = "\n".join(text_content)
            tokens = re.split(r'\s+', full_text)
            domains = []
            for token in tokens:
                token = token.strip()
                if not token:
                    continue
                if token.startswith("http://") or token.startswith("https://") or (len(token) > 4 and "." in token):
                    try:
                        parsed = urllib.parse.urlparse(
                            token if token.startswith("http") else "http://" + token
                        )
                        netloc = parsed.netloc.split(":")[0]
                        if netloc:
                            domain = netloc.lower().lstrip("www.")
                            if "." in domain and not domain.endswith(".") and len(domain) > 3:
                                domains.append(domain)
                    except Exception:
                        pass

            for line in full_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                matches = re.findall(r'(?:https?://)?(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,63}(?:/[^\s]*)?', line)
                for match in matches:
                    try:
                        parsed = urllib.parse.urlparse(
                            match if match.startswith("http") else "http://" + match
                        )
                        netloc = parsed.netloc.split(":")[0]
                        if netloc:
                            domain = netloc.lower().lstrip("www.")
                            if "." in domain and not domain.endswith(".") and len(domain) > 3:
                                domains.append(domain)
                    except Exception:
                        pass

            df = pd.DataFrame({"domain": domains, "label": "phishing"})
            df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
            print(f"[OpenPhish] [OK] {len(df)} phishing domains loaded from local PDF.")
            return df
        except Exception as e:
            print(f"[OpenPhish] Error parsing local PDF: {e}. Falling back to download...")

    print("[OpenPhish] Downloading free feed ...")
    try:
        response = SESSION.get(OPENPHISH_URL, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()

        domains = []
        for raw_url in response.text.strip().splitlines():
            raw_url = raw_url.strip()
            if not raw_url:
                continue
            try:
                parsed = urllib.parse.urlparse(
                    raw_url if raw_url.startswith("http") else "http://" + raw_url
                )
                netloc = parsed.netloc.split(":")[0]
                if netloc:
                    domains.append(netloc.lower().lstrip("www."))
            except Exception:
                pass

        df = pd.DataFrame({"domain": domains, "label": "phishing"})
        df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
        print(f"[OpenPhish] [OK] {len(df)} phishing domains downloaded.")
        return df

    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        print(f"[OpenPhish] HTTP error {code}: {e}")
    except requests.exceptions.ConnectionError:
        print("[OpenPhish] Connection failed.")
    except Exception as e:
        print(f"[OpenPhish] Unexpected error: {e}")

    return pd.DataFrame(columns=["domain", "label"])


# ---------------------------------------------------------------------------
# 3-NEW. URLhaus (abuse.ch) -- no registration required
# ---------------------------------------------------------------------------
URLHAUS_CSV_URL = "https://urlhaus.abuse.ch/downloads/csv_recent/"


def download_urlhaus() -> pd.DataFrame:
    """
    Download the URLhaus recent-URLs CSV from abuse.ch.

    The file header line is itself a comment ('# id,dateadded,...') so we must
    strip only the leading '# ' from that one line, not discard it entirely.
    """
    print("[URLhaus] Downloading abuse.ch CSV ...")
    try:
        response = SESSION.get(URLHAUS_CSV_URL, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()

        raw_lines = response.text.splitlines()
        header_line = None
        data_lines  = []
        for line in raw_lines:
            # URLhaus puts the CSV header as a commented line: '# id,dateadded,...'
            if line.startswith("# ") and "," in line and header_line is None:
                header_line = line[2:]   # strip the '# ' prefix to reveal the header
            elif not line.startswith("#"):
                data_lines.append(line)

        if header_line is None:
            print("[URLhaus] Header not found in response.")
            return pd.DataFrame(columns=["domain", "label"])

        from io import StringIO
        csv_text = header_line + "\n" + "\n".join(data_lines)
        df_raw = pd.read_csv(StringIO(csv_text), quotechar='"', on_bad_lines="skip")
        df_raw.columns = [c.strip().lower() for c in df_raw.columns]

        # URL column is named 'url'; 'urlhaus_link' is the reference link
        url_col = next(
            (c for c in df_raw.columns if c == "url" or
             ("url" in c and "urlhaus" not in c and "status" not in c)),
            None
        )
        if url_col is None:
            print(f"[URLhaus] URL column not found. Columns: {list(df_raw.columns)}")
            return pd.DataFrame(columns=["domain", "label"])

        domains = []
        for raw_url in df_raw[url_col].dropna():
            raw_url = str(raw_url).strip().strip('"')
            try:
                parsed = urllib.parse.urlparse(
                    raw_url if raw_url.startswith("http") else "http://" + raw_url
                )
                netloc = parsed.netloc.split(":")[0].lower().lstrip("www.")
                if netloc and "." in netloc:
                    domains.append(netloc)
            except Exception:
                pass

        df = pd.DataFrame({"domain": domains, "label": "phishing"})
        df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
        print(f"[URLhaus] [OK] {len(df)} phishing domains downloaded.")
        return df

    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        print(f"[URLhaus] HTTP error {code}: {e}")
    except requests.exceptions.ConnectionError:
        print("[URLhaus] Connection failed.")
    except Exception as e:
        print(f"[URLhaus] Unexpected error: {e}")

    return pd.DataFrame(columns=["domain", "label"])


# PhishStats exposes a REST API; the legacy static CSV has been removed.
# API: GET https://phishstats.info:2096/api/phishing?_where=(score,gte,7)&_size=5000
PHISHSTATS_API = "https://phishstats.info:2096/api/phishing"


def download_phishstats(min_score: float = 7.0, page_size: int = 5000) -> pd.DataFrame:
    """
    Download high-confidence phishing URLs from the PhishStats REST API.
    Filters to entries with score >= min_score (0-10 scale, 10 = confirmed).
    """
    print(f"[PhishStats] Downloading via REST API (score >= {min_score}) ...")
    try:
        params = {
            "_where": f"(score,gte,{min_score})",
            "_size":  page_size,
            "_sort":  "-date",
        }
        response = SESSION.get(PHISHSTATS_API, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        records = response.json()

        if not isinstance(records, list):
            print(f"[PhishStats] Unexpected response shape: {type(records)}")
            return pd.DataFrame(columns=["domain", "label"])

        domains = []
        for rec in records:
            raw_url = rec.get("url", "") or ""
            raw_url = raw_url.strip()
            if not raw_url:
                continue
            try:
                parsed = urllib.parse.urlparse(
                    raw_url if raw_url.startswith("http") else "http://" + raw_url
                )
                netloc = parsed.netloc.split(":")[0].lower().lstrip("www.")
                if netloc and "." in netloc:
                    domains.append(netloc)
            except Exception:
                pass

        df = pd.DataFrame({"domain": domains, "label": "phishing"})
        df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
        print(f"[PhishStats] [OK] {len(df)} phishing domains downloaded.")
        return df

    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        print(f"[PhishStats] HTTP error {code}: {e}")
    except requests.exceptions.ConnectionError:
        print("[PhishStats] Connection failed (API may require direct port access).")
    except Exception as e:
        print(f"[PhishStats] Unexpected error: {e}")

    return pd.DataFrame(columns=["domain", "label"])


# Try multiple known URL patterns (repo was reorganised; branch renamed main)
PHISHDB_URLS = [
    "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Domain.Database/main/phishing-domains-ACTIVE.txt",
    "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Domain.Database/master/phishing-domains-ACTIVE.txt",
    "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Domain.Database/main/ALL-phishing-domains.lst",
    "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Domain.Database/master/ALL-phishing-domains.lst",
]


def download_phishing_database() -> pd.DataFrame:
    """
    Download the Phishing.Domain.Database active domains list from GitHub.
    Tries several known URL patterns in case the repo structure changed.
    """
    print("[Phishing.DB] Downloading mitchellkrogza/Phishing.Domain.Database ...")
    for url in PHISHDB_URLS:
        try:
            response = SESSION.get(url, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()

            domains = []
            for line in response.text.splitlines():
                domain = line.strip().lower()
                if domain and not domain.startswith("#") and "." in domain:
                    domains.append(domain)

            if domains:
                df = pd.DataFrame({"domain": domains, "label": "phishing"})
                df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
                print(f"[Phishing.DB] [OK] {len(df)} phishing domains from {url.split('/')[-1]}")
                return df

        except requests.exceptions.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            print(f"[Phishing.DB] HTTP {code} for {url.split('/')[-1]} -- trying next ...")
        except requests.exceptions.ConnectionError:
            print(f"[Phishing.DB] Connection failed for {url.split('/')[-1]} -- trying next ...")
        except Exception as e:
            print(f"[Phishing.DB] Error for {url.split('/')[-1]}: {e} -- trying next ...")

    print("[Phishing.DB] All URL patterns exhausted -- skipping.")
    return pd.DataFrame(columns=["domain", "label"])


# ---------------------------------------------------------------------------
# 3. Tranco (Legitimate)
# ---------------------------------------------------------------------------
TRANCO_API_URL = "https://tranco-list.eu/api/lists/date/"  # GET /api/lists/date/YYYY-MM-DD
TRANCO_DOWNLOAD_BASE = "https://tranco-list.eu/download/"  # /{list_id}/{n}
TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"
TRANCO_SAMPLE_SIZE = 15_000


def _get_latest_tranco_id() -> str:
    """
    Query the Tranco API to retrieve the most recent published list ID.
    Falls back to an empty string on failure.
    """
    try:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        resp = SESSION.get(TRANCO_API_URL + today, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            # Response may be a dict with 'list_id' or a list of entries
            if isinstance(data, dict) and "list_id" in data:
                return data["list_id"]
            if isinstance(data, list) and data and "list_id" in data[0]:
                return data[0]["list_id"]
        # Try yesterday
        yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
        resp = SESSION.get(TRANCO_API_URL + yesterday, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and "list_id" in data:
                return data["list_id"]
            if isinstance(data, list) and data and "list_id" in data[0]:
                return data[0]["list_id"]
    except Exception:
        pass
    return ""


def download_tranco() -> pd.DataFrame:
    """
    Download the Tranco Top-1M list.

    Strategy (in order):
      1. Check for local tranco_YW9WG-1m.csv/top-1m.csv directory/file
      2. Check for local tranco_YW9WG-1m.csv.zip file
      3. Fetch the latest list ID from the Tranco API, download a sample via direct URL
      4. Download the full zip and extract the top N rows
      5. Return empty DataFrame
    """
    # Strategy 1: Check for local CSV folder or file
    local_csv = os.path.join(PROJECT_ROOT, "tranco_YW9WG-1m.csv", "top-1m.csv")
    if os.path.exists(local_csv):
        print(f"[Tranco] Found local CSV {local_csv}. Loading...")
        try:
            df_raw = pd.read_csv(local_csv, names=["rank", "domain"], nrows=TRANCO_SAMPLE_SIZE, header=None)
            df = df_raw[["domain"]].copy()
            df["label"] = "legitimate"
            df["domain"] = df["domain"].str.lower()
            df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
            print(f"[Tranco] [OK] {len(df)} legitimate domains loaded from local CSV.")
            return df
        except Exception as e:
            print(f"[Tranco] Error loading local CSV: {e}")

    # Strategy 2: Check for local ZIP file
    local_zip = os.path.join(PROJECT_ROOT, "tranco_YW9WG-1m.csv.zip")
    if os.path.exists(local_zip):
        print(f"[Tranco] Found local ZIP {local_zip}. Extracting...")
        try:
            with zipfile.ZipFile(local_zip) as z:
                filename = next((name for name in z.namelist() if name.endswith(".csv")), z.namelist()[0])
                with z.open(filename) as f:
                    df_raw = pd.read_csv(f, names=["rank", "domain"], nrows=TRANCO_SAMPLE_SIZE, header=None)
            df = df_raw[["domain"]].copy()
            df["label"] = "legitimate"
            df["domain"] = df["domain"].str.lower()
            df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
            print(f"[Tranco] [OK] {len(df)} legitimate domains loaded from local ZIP.")
            return df
        except Exception as e:
            print(f"[Tranco] Error loading local ZIP: {e}")

    print("[Tranco] Downloading Top-1M list ...")

    # Strategy 3: Dynamic list ID via Tranco API
    list_id = _get_latest_tranco_id()
    if list_id:
        try:
            sample_url = f"{TRANCO_DOWNLOAD_BASE}{list_id}/{TRANCO_SAMPLE_SIZE}"
            print(f"[Tranco] Using list ID '{list_id}', fetching {TRANCO_SAMPLE_SIZE} rows ...")
            resp = SESSION.get(sample_url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            lines = resp.text.strip().splitlines()
            domains = [line.split(",")[1].strip().lower()
                       for line in lines if "," in line]
            if domains:
                df = pd.DataFrame({"domain": domains, "label": "legitimate"})
                df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
                print(f"[Tranco] [OK] {len(df)} legitimate domains (direct sample).")
                return df
        except requests.exceptions.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            print(f"[Tranco] Direct sample HTTP error {code} -- trying zip download ...")
        except Exception as e:
            print(f"[Tranco] Direct sample error: {e} -- trying zip download ...")

    # Strategy 4: Download the full zip
    try:
        print("[Tranco] Downloading top-1m.csv.zip ...")
        response = SESSION.get(TRANCO_ZIP_URL, timeout=120, stream=True)
        response.raise_for_status()
        content = b"".join(response.iter_content(chunk_size=65536))
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            filename = z.namelist()[0]
            with z.open(filename) as f:
                df_raw = pd.read_csv(f, names=["rank", "domain"],
                                     nrows=TRANCO_SAMPLE_SIZE, header=None)
        df = df_raw[["domain"]].copy()
        df["label"] = "legitimate"
        df["domain"] = df["domain"].str.lower()
        df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
        print(f"[Tranco] [OK] {len(df)} legitimate domains (zip).")
        return df
    except zipfile.BadZipFile:
        print("[Tranco] Bad zip received.")
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        print(f"[Tranco] Zip HTTP error {code}: {e}")
    except requests.exceptions.ConnectionError:
        print("[Tranco] Connection failed.")
    except Exception as e:
        print(f"[Tranco] Zip error: {e}")

    print("[Tranco] All strategies failed -- no legitimate data fetched.")
    return pd.DataFrame(columns=["domain", "label"])


# ---------------------------------------------------------------------------
# 4. Newly-Registered Domains -- "Suspected"
# ---------------------------------------------------------------------------
WHOISDS_URL_TEMPLATE = (
    "https://www.whoisds.com/whois-database/newly-registered-domains/"
    "{date}/nrd"
)


def download_nrd_suspected(lookback_days: int = 3) -> pd.DataFrame:
    """
    Attempt to download newly-registered domains from WhoisDS free daily lists.
    Falls back to synthetic generation if unavailable.
    """
    import base64

    print("[NRD] Downloading newly-registered domains (WhoisDS) ...")
    all_domains: list = []

    for day_offset in range(1, lookback_days + 1):
        date_str = (datetime.now(timezone.utc) - timedelta(days=day_offset)).strftime("%Y-%m-%d")
        encoded = base64.b64encode(f"{date_str}.zip".encode()).decode()
        url = WHOISDS_URL_TEMPLATE.format(date=encoded)

        try:
            response = SESSION.get(url, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                for name in z.namelist():
                    with z.open(name) as f:
                        lines = f.read().decode(errors="replace").splitlines()
                        for line in lines:
                            domain = line.strip().lower()
                            if domain and "." in domain and not domain.startswith("#"):
                                all_domains.append(domain)
            print(f"[NRD] {date_str}: {len(all_domains)} cumulative domains.")
        except zipfile.BadZipFile:
            print(f"[NRD] Bad zip for {date_str} -- skipping.")
        except requests.exceptions.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            print(f"[NRD] HTTP {code} for {date_str} -- skipping.")
        except requests.exceptions.ConnectionError:
            print(f"[NRD] Connection failed for {date_str} -- skipping.")
        except Exception as e:
            print(f"[NRD] Error for {date_str}: {e} -- skipping.")

    if all_domains:
        df = pd.DataFrame({"domain": list(set(all_domains)), "label": "suspected"})
        df = df.drop_duplicates(subset=["domain"]).reset_index(drop=True)
        print(f"[NRD] [OK] {len(df)} suspected (NRD) domains total.")
        return df

    print("[NRD] WhoisDS unavailable -- generating synthetic suspected domains ...")
    return _generate_synthetic_suspected(n=5000)


def _generate_synthetic_suspected(n: int = 5000) -> pd.DataFrame:
    """
    Generate synthetic 'suspected' domains that mimic newly-registered domain
    characteristics: generic high-risk TLDs, numeric suffixes, hyphen-heavy names,
    short random-looking labels.  Last-resort fallback when no live NRD feed is available.
    """
    import random
    import string

    random.seed(42)

    risky_tlds = ["xyz", "top", "online", "site", "club", "info", "buzz",
                  "icu", "work", "click", "link", "shop", "store", "app"]
    prefixes = ["my", "get", "new", "fast", "best", "pro", "free", "quick",
                "smart", "easy", "safe", "hot", "cool", "top", "go", "try"]
    nouns = ["service", "portal", "hub", "zone", "space", "place", "base",
             "point", "spot", "page", "center", "site", "web", "net", "lab",
             "desk", "link", "node", "box", "bay", "pad", "home", "app"]

    domains = set()
    while len(domains) < n:
        pattern = random.choice(["prefix-noun", "noun-num", "random-alpha", "prefix-num-noun"])

        if pattern == "prefix-noun":
            d = f"{random.choice(prefixes)}-{random.choice(nouns)}"
        elif pattern == "noun-num":
            d = f"{random.choice(nouns)}{random.randint(10, 9999)}"
        elif pattern == "random-alpha":
            length = random.randint(6, 14)
            d = "".join(random.choices(string.ascii_lowercase + string.digits, k=length))
        else:
            d = f"{random.choice(prefixes)}{random.randint(1, 99)}-{random.choice(nouns)}"

        tld = random.choice(risky_tlds)
        domains.add(f"{d}.{tld}")

    df = pd.DataFrame({"domain": list(domains), "label": "suspected"})
    print(f"[NRD] [OK] Generated {len(df)} synthetic suspected domains (fallback).")
    return df


# ---------------------------------------------------------------------------
# Hardcoded offline sample (fully offline / CI fallback)
# ---------------------------------------------------------------------------
def _hardcoded_sample() -> pd.DataFrame:
    data = {
        "domain": [
            "google.com", "github.com", "amazon.com", "apple.com", "microsoft.com",
            "wikipedia.org", "linkedin.com", "twitter.com", "netflix.com", "paypal.com",
            "paypal-login-secure.tk", "secure-apple-id-verify.ml", "amazon-account-update.ga",
            "microsoft-office365-login.cf", "netflix-payment-update.gq",
            "google-account-verify.xyz", "facebook-security-check.info",
            "chase-bank-secure-login.tk", "wellsfargo-account-alert.ml",
            "login-credential-verify.com",
            "my-service42.xyz", "getportal99.top", "newzone2024.online",
            "quick-hub.site", "fast-app77.club", "bestpoint.info",
            "probase88.buzz", "smartlink.icu", "easyweb.work", "trynode.click",
        ],
        "label": ["legitimate"] * 10 + ["phishing"] * 10 + ["suspected"] * 10,
    }
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def main(target_size: int = 10_000, source: str = "all"):
    """
    Download, merge, balance, and save the dataset.

    Parameters
    ----------
    target_size : int
        Approximate total rows. Each of the 3 classes gets ~target_size // 3.
    source : str
        One of: 'all', 'phishtank', 'openphish', 'tranco', 'nrd'
    """
    per_class = target_size // 3
    print(f"\n{'='*60}")
    print(f"Dataset target: {target_size} rows (~{per_class} per class)")
    print(f"Sources: {source}")
    print(f"{'='*60}\n")

    # ---- Phishing (all 5 sources merged & deduped) ----
    phish_frames = []
    if source in ("all", "phishtank"):
        phish_frames.append(download_phishtank())
    if source in ("all", "openphish"):
        phish_frames.append(download_openphish())
    if source in ("all", "urlhaus"):
        phish_frames.append(download_urlhaus())
    if source in ("all", "phishstats"):
        phish_frames.append(download_phishstats())
    if source in ("all", "phishdb"):
        phish_frames.append(download_phishing_database())

    phish_df = (
        pd.concat(phish_frames, ignore_index=True).drop_duplicates(subset=["domain"])
        if phish_frames else pd.DataFrame(columns=["domain", "label"])
    )

    # ---- Legitimate ----
    legit_df = pd.DataFrame(columns=["domain", "label"])
    if source in ("all", "tranco"):
        legit_df = download_tranco()

    # ---- Suspected / NRD ----
    nrd_df = pd.DataFrame(columns=["domain", "label"])
    if source in ("all", "nrd"):
        nrd_df = download_nrd_suspected()

    # ---- Summary ----
    total_available = len(phish_df) + len(legit_df) + len(nrd_df)
    print(f"\nAvailable -- phishing: {len(phish_df)}, "
          f"legitimate: {len(legit_df)}, suspected: {len(nrd_df)}")

    if total_available < 30:
        print("\n[WARNING] Insufficient data from live sources. Using hardcoded sample dataset.")
        df = _hardcoded_sample()
    else:
        def _sample(frame: pd.DataFrame, n: int) -> pd.DataFrame:
            if len(frame) == 0:
                return frame
            replace = len(frame) < n
            actual_n = n if replace else min(n, len(frame))
            return frame.sample(n=actual_n, random_state=42, replace=replace)

        frames = []
        if len(phish_df) > 0:
            frames.append(_sample(phish_df, per_class))
        if len(legit_df) > 0:
            frames.append(_sample(legit_df, per_class))
        if len(nrd_df) > 0:
            frames.append(_sample(nrd_df, per_class))

        df = pd.concat(frames, ignore_index=True)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df["domain"] = df["domain"].str.strip().str.lower()
    df = df.dropna(subset=["domain", "label"]).drop_duplicates(subset=["domain"])

    # ---- Save full dataset ----
    raw_path = os.path.join(DATA_DIR, "dataset.csv")
    df.to_csv(raw_path, index=False)
    print(f"\n[OK] Saved {len(df)}-row dataset to {raw_path}")
    print(df["label"].value_counts().to_string())

    # ---- Save balanced sample (~210 rows) for the repo ----
    sample_frames = []
    for lbl in df["label"].unique():
        subset = df[df["label"] == lbl]
        sample_frames.append(subset.head(min(70, len(subset))))
    sample_df = (
        pd.concat(sample_frames)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )
    sample_path = os.path.join(DATA_DIR, "sample_dataset.csv")
    sample_df.to_csv(sample_path, index=False)
    print(f"[OK] Saved {len(sample_df)}-row sample to {sample_path}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download phishing / legitimate / suspected domain datasets."
    )
    parser.add_argument(
        "--source",
        choices=["all", "phishtank", "openphish", "urlhaus", "phishstats", "phishdb", "tranco", "nrd"],
        default="all",
        help="Which source to download (default: all).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=10_000,
        help="Target dataset size (default: 10000). Each class gets ~size//3 rows.",
    )
    args = parser.parse_args()
    main(target_size=args.size, source=args.source)
