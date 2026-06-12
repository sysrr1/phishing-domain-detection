"""
CLI Interface for Phishing Domain Detection.

Usage examples:
    # Predict a single domain
    python cli.py predict example-login.tk

    # Predict multiple domains
    python cli.py predict paypal-verify.com google.com suspicious-bank.xyz

    # Predict from a file (one domain per line)
    python cli.py predict-file domains.txt

    # Show model metrics
    python cli.py metrics
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.inference import predict_domain, predict_batch


def print_prediction(result: dict, verbose: bool = False):
    """Pretty-print a single prediction result."""
    label = result["label"]
    confidence = result["confidence"]
    domain = result["domain"]

    # Color coding for terminal
    if label == "phishing":
        color = "\033[91m"  # Red
        icon = "[!] "
    elif label == "suspected":
        color = "\033[93m"  # Yellow
        icon = "[?] "
    else:
        color = "\033[92m"  # Green
        icon = "[+] "
    reset = "\033[0m"

    print(f"\n{color}{icon} {domain}{reset}")
    print(f"   Label:      {color}{label.upper()}{reset}")
    print(f"   Confidence: {confidence:.2%}")

    if verbose:
        print("   Key Features:")
        features = result.get("features", {})
        important_keys = [
            "entropy", "num_suspicious_keywords", "has_brand_substring",
            "tld_is_high_risk", "is_punycode", "has_homoglyph",
            "min_edit_distance_to_brand", "uses_tunnelling_service",
            "num_hyphens", "num_digits",
        ]
        for key in important_keys:
            if key in features:
                val = features[key]
                print(f"     {key}: {val}")


def cmd_predict(args):
    """Handle the 'predict' subcommand."""
    results = predict_batch(args.domains)
    for r in results:
        print_prediction(r, verbose=args.verbose)
    print(f"\n{'-' * 50}")
    print(f"Total: {len(results)} domain(s) analysed.")


def cmd_predict_file(args):
    """Handle the 'predict-file' subcommand."""
    if not os.path.exists(args.file):
        print(f"Error: File '{args.file}' not found.")
        sys.exit(1)
    with open(args.file, "r") as f:
        domains = [line.strip() for line in f if line.strip()]
    if not domains:
        print("Error: File is empty.")
        sys.exit(1)
    print(f"Loaded {len(domains)} domain(s) from {args.file}\n")
    results = predict_batch(domains)
    for r in results:
        print_prediction(r, verbose=args.verbose)

    # Summary
    phishing = sum(1 for r in results if r["label"] == "phishing")
    legit = sum(1 for r in results if r["label"] == "legitimate")
    suspected = sum(1 for r in results if r["label"] == "suspected")
    print(f"\n{'-' * 50}")
    print(f"Summary: {len(results)} analysed | "
          f"\033[91m{phishing} phishing\033[0m | "
          f"\033[93m{suspected} suspected\033[0m | "
          f"\033[92m{legit} legitimate\033[0m")


def cmd_metrics(args):
    """Display saved model metrics."""
    metrics_path = os.path.join(PROJECT_ROOT, "data", "processed", "metrics.json")
    if not os.path.exists(metrics_path):
        print("No metrics found. Train the model first: python -m src.models.train")
        sys.exit(1)
    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    print("=" * 50)
    print("MODEL PERFORMANCE METRICS")
    print("=" * 50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"Train Size: {metrics.get('train_size', 'N/A')}")
    print(f"Test Size:  {metrics.get('test_size', 'N/A')}")
    print(f"Classes:    {metrics.get('class_names', 'N/A')}")
    print(f"\nConfusion Matrix:")
    cm = metrics.get("confusion_matrix", [])
    class_names = metrics.get("class_names", [])
    if cm and class_names:
        # Header
        header = "          " + "  ".join(f"{c:>10}" for c in class_names)
        print(header)
        for i, row in enumerate(cm):
            row_str = "  ".join(f"{v:>10}" for v in row)
            print(f"{class_names[i]:>10}{row_str}")

    print(f"\nTop Feature Importances:")
    fi = metrics.get("feature_importances", {})
    for i, (feat, imp) in enumerate(fi.items()):
        if i >= 10:
            break
        bar = "#" * int(imp * 100)
        print(f"  {feat:<35} {imp:.4f} {bar}")
    print(f"\nTrained at: {metrics.get('timestamp', 'N/A')}")


def main():
    parser = argparse.ArgumentParser(
        prog="phishing-detector",
        description="CLI for Phishing Domain Detection",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # predict
    p_predict = subparsers.add_parser("predict", help="Predict one or more domains")
    p_predict.add_argument("domains", nargs="+", help="Domain name(s) to classify")
    p_predict.add_argument("-v", "--verbose", action="store_true", help="Show detailed features")
    p_predict.set_defaults(func=cmd_predict)

    # predict-file
    p_file = subparsers.add_parser("predict-file", help="Predict domains from a file")
    p_file.add_argument("file", help="Path to text file (one domain per line)")
    p_file.add_argument("-v", "--verbose", action="store_true", help="Show detailed features")
    p_file.set_defaults(func=cmd_predict_file)

    # metrics
    p_metrics = subparsers.add_parser("metrics", help="Show model evaluation metrics")
    p_metrics.set_defaults(func=cmd_metrics)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
