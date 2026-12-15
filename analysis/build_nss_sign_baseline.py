"""Zero-parameter sentiment-sign direction baselines: predict "up" when the
daily aggregated news sentiment score is positive.

The manuscript reports these as IndoFinBERT-NSS-Sign and XLM-R-NSS-Sign. Every
other text-only arm in Experiment 3 puts a trained readout head on the encoder
output. This rule has no parameters and no training, so it bounds what the
readout head contributes and cannot overfit.

Two encoders are scored on identical labels and windows, so the comparison
isolates the encoder:
  * IndoFinBERT  -> `sentiment_nss`
  * XLM-R        -> `sentiment_nss_ext`  (the generic-encoder control)

Two coverage conventions are reported:
  * all_days   - no-news days score NSS = 0, which the rule reads as "not up".
                 Comparable to the other models on the same task size.
  * news_days  - restricted to days that carry news.

Runs no model; reads only files already on disk. The script first reproduces
Experiment 3's audit task size and Majority-classifier scores and stops if they
differ, so the scores here are comparable with the rest of the paper.

Usage:
    python analysis/build_nss_sign_baseline.py \
        --price-csv dataset/indonesian_stocks.csv \
        --exp2-dir results/exp2_covariate_ablation/v7_native_fusion \
        --exp3-dir results/exp3_late_fusion/v6_output \
        --out-dir results/derived
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
)

# The panel and price adjustments Experiment 3 used, so that this script scores
# exactly the same tasks as the fusion models.
EXCLUDED_TICKERS = {"AADI"}
CORPORATE_ACTIONS = [
    {"ticker": "ADRO", "ex_date": "2024-11-28", "factor": (3670.0 - 1358.18) / 3670.0},
    {"ticker": "PTBA", "ex_date": "2023-06-26", "factor": (3700.0 - 1090.0) / 3700.0},
]
PRICE_COLUMNS = ["close", "open", "high", "low", "average"]

WINDOWS = {
    "audit": ("2025-07-01", "2025-12-31"),
    "val_2025h1": ("2025-01-01", "2025-06-30"),
    "selection_2024h1": ("2024-01-01", "2024-06-30"),
}

# Experiment 3's audit task size, used as the correctness target for the label
# construction below (from its fusion_evaluation.csv).
EXPECTED_AUDIT_NONFLAT = 5045


def load_prices(price_path: Path) -> pd.DataFrame:
    prices = pd.read_csv(price_path, parse_dates=["date"])
    prices["ticker"] = (
        prices.ticker.astype(str).str.replace(".JK", "", regex=False).str.upper()
    )
    prices = prices[~prices.ticker.isin(EXCLUDED_TICKERS)].reset_index(drop=True)

    # Price columns arrive as int64 (rupiah). The adjustment factors are
    # fractional, so cast first: assigning floats into an int column is a
    # silent-truncation hazard that pandas currently warns about and will
    # eventually refuse.
    for column in PRICE_COLUMNS:
        if column in prices.columns:
            prices[column] = prices[column].astype(float)

    for action in CORPORATE_ACTIONS:
        ex_date = pd.Timestamp(action["ex_date"])
        mask = (prices.ticker == action["ticker"]) & (prices.date < ex_date)
        if not mask.any():
            raise ValueError(f"No pre-ex rows found for {action['ticker']}")
        for column in PRICE_COLUMNS:
            if column in prices.columns:
                prices.loc[mask, column] = prices.loc[mask, column] * action["factor"]
    return prices.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_labels(prices: pd.DataFrame) -> pd.DataFrame:
    grouped = prices.groupby("ticker", group_keys=False)
    prices = prices.copy()
    prices["next_close"] = grouped.close.shift(-1)
    change = prices.next_close - prices.close
    # Flat next-day moves are excluded, never mapped to "down" -- the same
    # convention Experiments 1-3 use for every direction metric.
    prices["direction"] = np.where(
        change > 0, 1.0, np.where(change < 0, 0.0, np.nan)
    )
    prices["is_flat"] = prices.next_close.notna() & change.eq(0)
    return prices[["ticker", "date", "close", "next_close", "direction", "is_flat"]]


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred) if len(set(y_pred)) > 1 else 0.0,
        "up_prediction_rate": float(np.mean(y_pred)),
    }


def verify_against_experiment3(labelled: pd.DataFrame, eval_csv: Path) -> None:
    """Fail loudly unless this script's labels match Experiment 3's own audit task."""
    start, end = WINDOWS["audit"]
    window = labelled[
        labelled.date.between(pd.Timestamp(start), pd.Timestamp(end))
    ]
    nonflat = window.direction.notna().sum()
    if nonflat != EXPECTED_AUDIT_NONFLAT:
        raise ValueError(
            f"Audit non-flat count is {nonflat}, expected "
            f"{EXPECTED_AUDIT_NONFLAT} from Experiment 3. The label construction "
            "here is not scoring the same task, so its numbers would not be "
            "comparable to the fusion models."
        )

    evaluated = window.dropna(subset=["direction"])
    truth = evaluated.direction.to_numpy()
    majority = np.full_like(truth, float(pd.Series(truth).mode().iloc[0]))
    mine = score(truth, majority)

    reference = pd.read_csv(eval_csv)
    row = reference[
        (reference.split == "audit") & (reference.model == "Majority")
    ].iloc[0]
    for metric, theirs in (
        ("accuracy", row.accuracy), ("macro_f1", row.macro_f1),
    ):
        if abs(mine[metric] - theirs) > 1e-6:
            raise ValueError(
                f"Majority-classifier {metric} is {mine[metric]:.6f} here but "
                f"{theirs:.6f} in Experiment 3; the labels differ."
            )
    print(
        f"Label check OK: audit non-flat {nonflat}, Majority accuracy "
        f"{mine['accuracy']:.6f} and Macro-F1 {mine['macro_f1']:.6f} both match "
        "Experiment 3 exactly."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--price-csv", required=True, type=Path)
    parser.add_argument("--exp2-dir", required=True, type=Path,
                        help="Experiment 2 output folder (holds daily_sentiment_covariates.parquet)")
    parser.add_argument("--exp3-dir", required=True, type=Path,
                        help="Experiment 3 output folder (holds fusion_evaluation.csv)")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    out_csv = args.out_dir / "nss_sign_baseline.csv"

    prices = load_prices(args.price_csv)
    labelled = build_labels(prices)
    verify_against_experiment3(labelled, args.exp3_dir / "fusion_evaluation.csv")

    sentiment = pd.read_parquet(args.exp2_dir / "daily_sentiment_covariates.parquet")
    sentiment["ticker"] = sentiment.ticker.astype(str).str.upper()
    panel = labelled.merge(sentiment, on=["ticker", "date"], how="left")
    panel["has_news"] = panel.news_count.fillna(0).gt(0)

    encoders = {"IndoFinBERT": "sentiment_nss", "XLM-R": "sentiment_nss_ext"}
    rows = []
    for window_name, (start, end) in WINDOWS.items():
        window = panel[
            panel.date.between(pd.Timestamp(start), pd.Timestamp(end))
        ].dropna(subset=["direction"])
        for coverage in ("all_days", "news_days"):
            subset = window if coverage == "all_days" else window[window.has_news]
            truth = subset.direction.to_numpy()
            if len(truth) == 0:
                continue
            for encoder, column in encoders.items():
                nss = subset[column].fillna(0.0).to_numpy()
                prediction = (nss > 0).astype(float)
                rows.append({
                    "window": window_name, "coverage": coverage,
                    "model": f"{encoder}-NSS-Sign",
                    "news_coverage_pct": 100.0 * subset.has_news.mean(),
                    **score(truth, prediction),
                })
            majority = np.full_like(
                truth, float(pd.Series(truth).mode().iloc[0])
            )
            rows.append({
                "window": window_name, "coverage": coverage, "model": "Majority",
                "news_coverage_pct": 100.0 * subset.has_news.mean(),
                **score(truth, majority),
            })

    result = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_csv, index=False)

    pd.set_option("display.width", 200)
    for window_name in WINDOWS:
        block = result[result.window == window_name]
        if block.empty:
            continue
        print(f"\n=== {window_name} ===")
        print(
            block[[
                "coverage", "model", "n", "news_coverage_pct", "accuracy",
                "macro_f1", "balanced_accuracy", "mcc", "up_prediction_rate",
            ]].round(4).to_string(index=False)
        )

    print(f"\nWrote {out_csv}  ({len(result)} rows)")


if __name__ == "__main__":
    main()
