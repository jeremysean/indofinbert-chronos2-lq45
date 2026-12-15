"""Build the ARB regime-conformance table.

IDX auto-rejection (ARA/ARB) bands moved through three regimes over the
panel's history (dates and rule from IDX decision Kep-00055/BEI/03-2023):
  - before 2023-06-05: ARA tiered by price (35/25/20%), ARB flat -7%
  - 2023-06-05 .. 2023-09-03: ARA tiered, ARB flat -15%
  - from 2023-09-04: ARA and ARB both tiered, symmetric (35/25/20%)

This script classifies every single-session return in the price panel by
its regime and price tier, reports how many sessions land at the floor
(a "locked-limit" session -- the return is as negative as the ARB rule
allows) and flags any return that exceeds its own band. It does
not repair or exclude anything -- it is a market-characterisation report,
reusing the `ara_band`/`arb_band` formulas and the 0.01 tick tolerance that
the Experiment 1 notebook (`experiments/experiment_1_benchmark.ipynb`)
applies in its corporate-action guard, so both use the same band definition.

Usage:
    python analysis/build_arb_regime_table.py \
        --price-csv "dataset/indonesian_stocks.csv" \
        --out-dir results/derived
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARB_PHASE1 = pd.Timestamp("2023-06-05")
ARB_PHASE2 = pd.Timestamp("2023-09-04")
BAND_TOLERANCE = 0.01  # tick-rounding cushion, same value as in the Experiment 1 notebook

REGIME_LABELS = {
    0: "pre-2023-06-05 (ARB flat -7%)",
    1: "2023-06-05..2023-09-03 (ARB flat -15%)",
    2: "from 2023-09-04 (ARB tiered, symmetric with ARA)",
}


def ara_band(prev_close):
    prev_close = np.asarray(prev_close, dtype=float)
    return np.where(prev_close < 200, .35, np.where(prev_close <= 5000, .25, .20))


def arb_band(prev_close, dates):
    dates = pd.to_datetime(pd.Series(dates).to_numpy())
    return np.where(dates < ARB_PHASE1, .07,
                     np.where(dates < ARB_PHASE2, .15, ara_band(prev_close)))


def price_tier(prev_close):
    prev_close = np.asarray(prev_close, dtype=float)
    return np.where(prev_close < 200, "Rp<200",
                     np.where(prev_close <= 5000, "Rp200-5000", "Rp>5000"))


def regime_of(dates):
    dates = pd.to_datetime(pd.Series(dates).to_numpy())
    return np.where(dates < ARB_PHASE1, 0, np.where(dates < ARB_PHASE2, 1, 2))


def build_conformance_table(price_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(price_csv, parse_dates=["date"])
    ordered = raw.sort_values(["ticker", "date"]).reset_index(drop=True)
    prev_close = ordered.groupby("ticker")["close"].shift()
    ret = ordered["close"] / prev_close - 1.0

    valid = ret.notna()
    band = np.where(ret.to_numpy() >= 0, ara_band(prev_close), arb_band(prev_close, ordered["date"]))
    at_floor = valid.to_numpy() & (ret.abs().to_numpy() >= (band - BAND_TOLERANCE)) \
        & (ret.abs().to_numpy() <= (band + BAND_TOLERANCE))
    breach = valid.to_numpy() & (ret.abs().to_numpy() > band + BAND_TOLERANCE)

    detail = pd.DataFrame({
        "ticker": ordered["ticker"], "date": ordered["date"],
        "prev_close": prev_close, "return": ret, "band": band,
        "arb_floor": arb_band(prev_close, ordered["date"]),
        "regime": np.where(valid, regime_of(ordered["date"]), np.nan),
        "price_tier": price_tier(prev_close),
        "at_floor": at_floor, "breach": breach,
    })[valid.to_numpy()]
    detail["regime_label"] = detail["regime"].map(REGIME_LABELS)

    # ARB (downside) conformance only. Restricting to ret<0 avoids mixing in ARA's
    # (upside) tiered ceiling, which follows a different rule in the two
    # flat-ARB regimes and would otherwise contaminate "first band seen".
    downside = detail[detail["return"] < 0]
    conformance = downside.groupby(["regime_label", "price_tier"]).agg(
        n_negative_returns=("return", "size"),
        theoretical_arb_floor=("arb_floor", "first"),
        n_at_floor=("at_floor", "sum"),
        n_breach=("breach", "sum"),
        most_negative_return=("return", "min"),
    ).reset_index()
    conformance["theoretical_arb_floor"] = -conformance["theoretical_arb_floor"]
    return detail, conformance.sort_values(["regime_label", "price_tier"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price-csv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    detail, conformance = build_conformance_table(args.price_csv)

    csv_path = args.out_dir / "arb_regime_conformance.csv"
    conformance.to_csv(csv_path, index=False)

    print(f"Wrote {csv_path}")
    print(conformance.round(5).to_string(index=False))
    print(f"\nTotal breaches (single-session, band-exceeding): {int(detail.breach.sum())}"
          f" / {len(detail):,} returns — should be 0 for a clean price panel;"
          f" a nonzero count here means the price panel or the corporate-action repairs "
          f"changed since that was last confirmed and needs re-investigating, not silently trusting.")


if __name__ == "__main__":
    main()
