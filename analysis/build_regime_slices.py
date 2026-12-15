"""Build regime and coverage slices of the Experiment 1-3 results: news vs.
no-news days, high vs. low market volatility, and IDX-IC sector. News/no-news is the essential one --
if IndoFinBERT sentiment helps anywhere, it should be on days with actual
news coverage, and pooling news/no-news origins together dilutes any such
effect to zero before it can be seen.

Reads only executed Kaggle output CSVs already on disk (Experiment 1's per-task
WQL results, Experiment 2's per-task results, the sentiment daily
features, the raw price panel for the volatility bucket, and
dataset/reference/idx_sector_mapping.csv for sector) -- it runs no model.

Sector mapping provenance: dataset/reference/idx_sector_mapping.csv was
pulled 2026-09-07 from the community-maintained
wildangunawan/Dataset-Saham-IDX GitHub dataset, which uses IDX's own 11-sector
IDX-IC taxonomy (confirmed against gopublic.idx.co.id's official sector list).
44 of 45 study tickers matched directly; AADI (missing from that dataset,
likely too recent a listing) was assigned "Energy" by analogy to its parent
ADRO, but AADI already contributes zero forecasting tasks in this study
(excluded at MIN_HISTORY), so that one manual label affects no reported
number. Some sectors have very few constituents in this 44-ticker universe
(Properties & Real Estate: 1 ticker; Industrials, Technology, Healthcare: 2
each) -- report n_tasks alongside any sector-level skill number rather than
treating those cells as equally powered to the 9-10-ticker sectors.

Before/after-market-close publication-timing slices are not built here;
analysis/build_publication_timing_slice.py does them, because they need the
raw article timestamps.

Usage:
    python analysis/build_regime_slices.py \
        --price-csv "dataset/indonesian_stocks.csv" \
        --sector-csv dataset/reference/idx_sector_mapping.csv \
        --part5-dir results/exp1_benchmark/v6_output \
        --part6-native-dir results/exp2_covariate_ablation/v7_native_fusion \
        --part6-fusion-dir results/exp3_late_fusion/v6_output \
        --out-dir results/derived

    Flag names still say part5/part6 from an earlier numbering: --part5-dir is the
    Experiment 1 output, --part6-native-dir the Experiment 2 output and
    --part6-fusion-dir the Experiment 3 output.

    The directories above are the current reference runs. Do not point this
    script at the earlier calibration-defect run or at the superseded
    Experiment 2 and 3 runs: the superseded Experiment 2 run has no
    NewsActivity variant and lacks the comparability fixes, so its slices
    cannot be compared with these.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_has_news(part6_fusion_dir: Path, daily_sentiment_csv: Path) -> pd.DataFrame:
    """Prefer fusion_daily_panel.csv's own has_news column (the flag the
    experiment notebooks condition on); fall back to n_articles>0 from
    daily_sentiment_features.csv if that file isn't available."""
    panel_path = part6_fusion_dir / "fusion_daily_panel.csv" if part6_fusion_dir else None
    if panel_path and panel_path.exists():
        panel = pd.read_csv(panel_path, usecols=["ticker", "date", "has_news"], parse_dates=["date"])
        return panel.rename(columns={"date": "origin_date"})
    daily = pd.read_csv(daily_sentiment_csv, parse_dates=["date"])
    daily["has_news"] = (daily["n_articles"] > 0).astype(int)
    return daily[["ticker", "date", "has_news"]].rename(columns={"date": "origin_date"})


def load_volatility_bucket(price_csv: Path, origin_dates: pd.Series, window: int = 20) -> pd.DataFrame:
    """Trailing `window`-day pooled (cross-ticker) realized daily-return std
    ending at each date, then split at the median observed across this
    study's own origin dates (not full history) into high/low buckets."""
    raw = pd.read_csv(price_csv, parse_dates=["date"])
    raw = raw.sort_values(["ticker", "date"])
    raw["ret"] = raw.groupby("ticker")["close"].pct_change()
    daily_std = raw.groupby("date")["ret"].std().rename("pooled_daily_std")
    trailing = daily_std.rolling(window, min_periods=window // 2).mean().rename("trailing_vol")
    trailing = trailing.reset_index()

    study_dates = pd.DataFrame({"origin_date": pd.to_datetime(origin_dates.unique())})
    merged = study_dates.merge(trailing, left_on="origin_date", right_on="date", how="left").drop(columns="date")
    median_vol = merged["trailing_vol"].median()
    merged["vol_bucket"] = np.where(merged["trailing_vol"] >= median_vol, "high_vol", "low_vol")
    merged.attrs["median_vol"] = median_vol
    return merged[["origin_date", "trailing_vol", "vol_bucket"]]


def summarize(tasks: pd.DataFrame, group_cols: list[str], naive_model: str = "Naive") -> pd.DataFrame:
    agg = tasks.groupby(group_cols + ["model"]).agg(
        wql=("wql", "mean"), coverage90=("coverage90", "mean"), n_tasks=("wql", "size"),
    ).reset_index()
    naive = agg[agg.model == naive_model][group_cols + ["wql"]].rename(columns={"wql": "naive_wql"})
    agg = agg.merge(naive, on=group_cols, how="left")
    agg["skill_vs_naive"] = (agg["naive_wql"] - agg["wql"]) / agg["naive_wql"]
    return agg.drop(columns="naive_wql")


def load_sector_map(sector_csv: Path) -> pd.DataFrame:
    return pd.read_csv(sector_csv)[["ticker", "idx_ic_sector"]]


def _all_slices(tasks: pd.DataFrame, naive_model: str) -> pd.DataFrame:
    news_slice = summarize(tasks, ["split", "horizon", "has_news"], naive_model)
    news_slice["slice_type"] = "news_vs_no_news"
    news_slice = news_slice.rename(columns={"has_news": "slice_value"})

    vol_slice = summarize(tasks.dropna(subset=["vol_bucket"]), ["split", "horizon", "vol_bucket"], naive_model)
    vol_slice["slice_type"] = "volatility_regime"
    vol_slice = vol_slice.rename(columns={"vol_bucket": "slice_value"})

    sector_slice = summarize(tasks.dropna(subset=["idx_ic_sector"]), ["split", "horizon", "idx_ic_sector"], naive_model)
    sector_slice["slice_type"] = "idx_ic_sector"
    sector_slice = sector_slice.rename(columns={"idx_ic_sector": "slice_value"})

    return pd.concat([news_slice, vol_slice, sector_slice], ignore_index=True)


def build_part5_slices(part5_dir: Path, has_news: pd.DataFrame, vol_bucket: pd.DataFrame,
                        sector_map: pd.DataFrame) -> pd.DataFrame:
    tasks = pd.read_csv(
        part5_dir / "chronos_backtest_task_results.csv", parse_dates=["origin_date"],
        usecols=["split", "ticker", "origin_date", "horizon", "model", "wql", "coverage90"])
    tasks = tasks[tasks.split == "audit"]  # the reportable, headline split
    tasks = tasks.merge(has_news, on=["ticker", "origin_date"], how="left")
    tasks["has_news"] = tasks["has_news"].fillna(0).astype(int).map({0: "no_news", 1: "has_news"})
    tasks = tasks.merge(vol_bucket, on="origin_date", how="left")
    tasks = tasks.merge(sector_map, on="ticker", how="left")

    combined = _all_slices(tasks, naive_model="Naive")
    combined["source_part"] = "part5"
    return combined


def build_part6_native_slices(part6_dir: Path, has_news: pd.DataFrame, vol_bucket: pd.DataFrame,
                               sector_map: pd.DataFrame) -> pd.DataFrame:
    tasks = pd.read_csv(
        part6_dir / "native_covariate_task_metrics.csv", parse_dates=["origin_date"],
        usecols=["split", "ticker", "origin_date", "horizon", "model", "wql", "coverage90"])
    tasks = tasks[tasks.split == "audit"]
    tasks = tasks.merge(has_news, on=["ticker", "origin_date"], how="left")
    tasks["has_news"] = tasks["has_news"].fillna(0).astype(int).map({0: "no_news", 1: "has_news"})
    tasks = tasks.merge(vol_bucket, on="origin_date", how="left")
    tasks = tasks.merge(sector_map, on="ticker", how="left")

    combined = _all_slices(tasks, naive_model="Chronos-U-ICL")
    combined = combined.rename(columns={"skill_vs_naive": "skill_vs_chronos_u_icl"})
    combined["source_part"] = "part6_native"
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price-csv", required=True, type=Path)
    parser.add_argument("--sector-csv", required=True, type=Path,
                         help="dataset/reference/idx_sector_mapping.csv")
    parser.add_argument("--part5-dir", required=True, type=Path)
    parser.add_argument("--part6-native-dir", type=Path, default=None)
    parser.add_argument("--part6-fusion-dir", type=Path, default=None)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    daily_sentiment_csv = (args.part6_fusion_dir / "daily_sentiment_features.csv"
                            if args.part6_fusion_dir else None)
    has_news = load_has_news(args.part6_fusion_dir, daily_sentiment_csv)
    sector_map = load_sector_map(args.sector_csv)

    part5_tasks_for_dates = pd.read_csv(
        args.part5_dir / "chronos_backtest_task_results.csv", usecols=["origin_date"])["origin_date"]
    vol_bucket = load_volatility_bucket(args.price_csv, part5_tasks_for_dates)

    part5_slices = build_part5_slices(args.part5_dir, has_news, vol_bucket, sector_map)
    frames = [part5_slices]
    if args.part6_native_dir is not None and (args.part6_native_dir / "native_covariate_task_metrics.csv").exists():
        frames.append(build_part6_native_slices(args.part6_native_dir, has_news, vol_bucket, sector_map))
    else:
        print("[regime-slices] SKIPPED — Experiment 2 output directory or file not found")

    combined = pd.concat(frames, ignore_index=True)
    csv_path = args.out_dir / "regime_slices.csv"
    combined.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path} ({len(combined)} rows)")
    print(combined.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
