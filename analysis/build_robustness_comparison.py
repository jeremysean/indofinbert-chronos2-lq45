"""Compare the main 44-ticker Experiment 1 run with the 38-ticker robustness run:
the delta between the two,  the 38-ticker full-history-only robustness run, on the audit split
(the reportable, headline split). The point is not either run's numbers in
isolation but whether the headline finding (Naive beats every Chronos-2
variant, every horizon) survives dropping the 6 recently-listed tickers that
serve as extra cross-series ICL context in the main run.

Usage:
    python analysis/build_robustness_comparison.py         --main-skill-csv results/exp1_benchmark/v6_output/chronos_paired_skill_ci.csv         --robustness-skill-csv results/exp1_robustness_38ticker/v6_output_38ticker_reference/chronos_paired_skill_ci.csv         --out-dir results/derived

Both runs use the same reference timeline (`experiments/experiment_1_benchmark.ipynb`;
the 38-ticker run differs only in `OUT_DIR` and `EXCLUDED_TICKERS`), so the
delta isolates the ticker-universe effect. An earlier 38-ticker run on a different timeline is superseded and must not be used.
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-skill-csv", required=True, type=Path)
    parser.add_argument("--robustness-skill-csv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    main = pd.read_csv(args.main_skill_csv)
    main = main[main.split == "audit"][
        ["horizon", "model", "wql_skill_vs_naive", "skill_lo", "skill_hi"]
    ].rename(columns={"wql_skill_vs_naive": "skill_44", "skill_lo": "lo_44", "skill_hi": "hi_44"})

    robust = pd.read_csv(args.robustness_skill_csv)
    robust = robust[robust.split == "audit"][
        ["horizon", "model", "wql_skill_vs_naive", "skill_lo", "skill_hi"]
    ].rename(columns={"wql_skill_vs_naive": "skill_38", "skill_lo": "lo_38", "skill_hi": "hi_38"})

    merged = main.merge(robust, on=["horizon", "model"], how="outer", indicator=True)
    if (merged._merge != "both").any():
        missing = merged[merged._merge != "both"][["horizon", "model", "_merge"]]
        print("WARNING: model/horizon rows present in only one run:")
        print(missing.to_string(index=False))
    merged = merged.drop(columns="_merge")

    merged["ci_crosses_zero_44"] = (merged.lo_44 <= 0) & (merged.hi_44 >= 0)
    merged["ci_crosses_zero_38"] = (merged.lo_38 <= 0) & (merged.hi_38 >= 0)
    merged["significance_flip"] = merged.ci_crosses_zero_44 != merged.ci_crosses_zero_38
    merged["sign_flip"] = (merged.skill_44 > 0) != (merged.skill_38 > 0)
    merged["delta_skill"] = merged.skill_38 - merged.skill_44

    merged = merged.sort_values(["horizon", "model"])
    csv_path = args.out_dir / "robustness_38v44_comparison.csv"
    merged.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path} ({len(merged)} rows)")
    print(merged.round(4).to_string(index=False))

    flips = merged[merged.significance_flip | merged.sign_flip]
    print(f"\nRows where significance or sign changed between 44- and 38-ticker runs: {len(flips)}")
    if not flips.empty:
        print(flips[["horizon", "model", "skill_44", "skill_38",
                      "ci_crosses_zero_44", "ci_crosses_zero_38"]].round(4).to_string(index=False))
    print(f"\nHeadline check: every model negative on point estimate in both runs? "
          f"44-ticker: {(merged.skill_44 < 0).all()} | 38-ticker: {(merged.skill_38 < 0).all()}")


if __name__ == "__main__":
    main()
