"""
Train Delay Prediction CLI Runner (main.py)
===========================================
Runs the PySpark train delay prediction pipeline from the terminal.
Supports custom dataset paths, displays tabular execution progress,
and prints model metrics and ranked feature importances.
"""

import os
import sys
import argparse
from pipeline import run_pipeline, logger


def format_table(rows: list, headers: list) -> str:
    """Utility to print aligned terminal tables without external tabulate dependency."""
    col_widths = [len(h) for h in headers]
    for row in rows:
        for idx, val in enumerate(row):
            col_widths[idx] = max(col_widths[idx], len(str(val)))

    header_str = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    sep_str = "-+-".join("-" * col_widths[i] for i in range(len(headers)))
    row_strs = [" | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row)) for row in rows]
    return f"{header_str}\n{sep_str}\n" + "\n".join(row_strs)


def cli_progress_callback(pct: float, message: str):
    """Prints a styled terminal progress bar."""
    bar_len = 30
    filled = int(bar_len * pct)
    bar = "=" * filled + "-" * (bar_len - filled)
    print(f"\r[{bar}] {int(pct * 100):>3}% | {message}", end="", flush=True)
    if pct >= 1.0:
        print()


def main():
    parser = argparse.ArgumentParser(
        description="PySpark Train Delay Prediction Pipeline CLI Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # Default paths check both data/ and root workspace
    default_train = "data/ir_train.csv" if os.path.exists("data/ir_train.csv") else "ir_train.csv"
    default_test = "data/ir_test.csv" if os.path.exists("data/ir_test.csv") else "ir_test.csv"

    parser.add_argument("--train", type=str, default=default_train, help="Path to training CSV file")
    parser.add_argument("--test", type=str, default=default_test, help="Path to testing CSV file")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save artifacts and plots")

    args = parser.parse_args()

    print("=" * 75)
    print(" 🚆 PYSPARK TRAIN DELAY PREDICTION PIPELINE")
    print("=" * 75)
    print(f" Train Dataset: {args.train}")
    print(f" Test Dataset : {args.test}")
    print(f" Output Dir   : {args.output_dir}")
    print("-" * 75)

    if not os.path.exists(args.train):
        print(f"[ERROR] Train dataset not found at: {args.train}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.test):
        print(f"[ERROR] Test dataset not found at: {args.test}", file=sys.stderr)
        sys.exit(1)

    try:
        results = run_pipeline(
            train_path=args.train,
            test_path=args.test,
            progress_callback=cli_progress_callback,
            output_dir=args.output_dir
        )
    except Exception as e:
        print(f"\n[FATAL ERROR] Pipeline failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # 1. Dataset & Cleaning Summary
    print("\n" + "=" * 75)
    print(" 1. DATASET CLEANING & RECORD RETENTION SUMMARY")
    print("=" * 75)
    cleaning_rows = [
        [row["Step"], f"{row['Train Rows']:,}", f"{row['Test Rows']:,}"]
        for row in results["cleaning_table"]
    ]
    print(format_table(cleaning_rows, ["Cleaning Step", "Train Rows", "Test Rows"]))

    # 2. Class Balance
    print("\n" + "=" * 75)
    print(" 2. TARGET CLASS BALANCE")
    print("=" * 75)
    train_bal = results["class_balance"]["train"]
    if train_bal:
        print(f" Training Samples: {train_bal['total']:,}")
        print(f"   - On-Time (0) : {train_bal['0 (On-Time)']:,} ({100 - train_bal['delayed_pct']:.2f}%)")
        print(f"   - Delayed (1) : {train_bal['1 (Delayed)']:,} ({train_bal['delayed_pct']:.2f}%)")

    # 3. Model Evaluation Metrics
    metrics = results["metrics"]
    print("\n" + "=" * 75)
    print(f" 3. MODEL PERFORMANCE METRICS ({metrics.get('eval_source', 'Evaluation')})")
    print("=" * 75)
    metric_rows = [
        ["Accuracy", f"{metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)"],
        ["Weighted F1-Score", f"{metrics['f1_score']:.4f}"],
        ["Weighted Precision", f"{metrics['precision']:.4f}"],
        ["Weighted Recall", f"{metrics['recall']:.4f}"]
    ]
    print(format_table(metric_rows, ["Evaluation Metric", "Value"]))

    # Confusion matrix
    cm = metrics["confusion_matrix"]
    print("\nConfusion Matrix:")
    print(f"  True Negative  (Actual On-Time, Pred On-Time) : {cm[0][0]:,}")
    print(f"  False Positive (Actual On-Time, Pred Delayed) : {cm[0][1]:,}")
    print(f"  False Negative (Actual Delayed, Pred On-Time) : {cm[1][0]:,}")
    print(f"  True Positive  (Actual Delayed, Pred Delayed) : {cm[1][1]:,}")

    # 4. Ranked Feature Importances
    print("\n" + "=" * 75)
    print(" 4. TOP 10 RANKED FEATURE IMPORTANCES")
    print("=" * 75)
    feat_rows = [
        [idx + 1, item["feature"], f"{item['importance']:.4f}", f"{item['importance'] * 100:.2f}%"]
        for idx, item in enumerate(results["feature_importances"][:10])
    ]
    print(format_table(feat_rows, ["Rank", "Feature Name", "Importance", "Share (%)"]))

    # 5. Output Artifacts
    print("\n" + "=" * 75)
    print(" 5. GENERATED ARTIFACTS")
    print("=" * 75)
    print(f" - Trained Model : {results['model_path']}")
    print(f" - Metrics JSON  : {results['metrics_path']}")
    for chart_name, path in results["chart_paths"].items():
        if path:
            print(f" - Chart ({chart_name}) : {path}")

    print("\n[SUCCESS] Pipeline execution finished cleanly.\n")


if __name__ == "__main__":
    main()
