"""Apply family-wise / false-discovery multiplicity corrections to the skill
tests of Experiments 1-3, which the notebooks report per comparison.

Why this exists
---------------
Experiment 3 applies Holm correction internally. Experiments 1 and 2 do not
apply any multiplicity control: Experiment 1 reports 8 models x 3 horizons x 2
splits = 48 paired skill CIs, and Experiment 2 reports a grid of covariate-variant
comparisons. Reporting any of the positive results from those grids without a
correction (or without an explicit predeclaration defence) overstates them.

This script runs no model. It reads results that are already on disk:

  * Experiment 1, reference timeline (the current reference run): the downloaded CSV
    when present, otherwise parsed from the executed notebook's own embedded
    HTML table (located by column signature, not index). When both exist they
    are cross-checked and disagreement is fatal — the untracked download
    directories have silently gone stale in this project before, and the
    notebook is the one copy that cannot drift from its own run.
  * Experiment 1, 38-ticker full-history robustness run on the same reference
    timeline (2026-11-26): chronos_paired_skill_ci.csv.
  * Experiment 2 native covariates: native_covariate_paired_skill.csv.

Families are declared below BEFORE looking at which tests survive. Do not
redefine them to improve an outcome.

Both directions of each test are corrected separately, because the study makes
claims in both directions:

  * "beats" - H1: skill > 0. This is the direction that needs the correction
    most, since every positive result in this study comes out of a grid.
  * "loses" - H1: skill < 0. The study's headline ("Naive beats every model")
    lives here. Correcting it too is what makes the headline defensible.

Usage:  python analysis/build_multiplicity_correction.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V6 = ROOT / "results"
PART5_REF_NB = ROOT / "experiments" / "run_records" / "experiment_1_benchmark_executed.ipynb"
PART5_REF_CSV = (
    V6 / "exp1_benchmark" / "v6_output" / "chronos_paired_skill_ci.csv"
)
PART5_ROBUST38_CSV = (
    V6 / "exp1_robustness_38ticker"
    / "v6_output_38ticker_reference" / "chronos_paired_skill_ci.csv"
)
PART6A_CSV = (
    V6 / "exp2_covariate_ablation" / "v7_native_fusion"
    / "native_covariate_paired_skill.csv"
)
OUT_DIR = V6 / "derived"
OUT_CSV = OUT_DIR / "multiplicity_correction.csv"

ALPHA = 0.05

# Column signature that identifies Experiment 1's paired-skill table among all the
# DataFrames the notebook displays. Matching on content rather than on a cell
# index means an inserted cell upstream cannot silently select the wrong table.
PART5_SIGNATURE = {
    "split", "horizon", "model", "wql_skill_vs_naive",
    "skill_lo", "skill_hi", "bootstrap_nonpositive_fraction",
}


def infer_bootstrap_draws(fractions: pd.Series) -> int:
    """Recover B from bootstrap fractions of the form k/(B+1).

    The fractions are the only record of the bootstrap resolution, and the
    p-value floor depends on it: a reported 0.0 means "no draw crossed", i.e.
    p < 1/(B+1), not p == 0. Clamping to that floor keeps Holm honest instead
    of letting an exact zero dominate the step-down sequence for free.
    """
    # Fractions parsed out of a displayed table are rounded to ~6 decimals, so
    # k/(B+1) does not recover exactly. Allow the tolerance that rounding alone
    # can produce, and require exactly one candidate to fit, so an ambiguous or
    # unexpected resolution still fails loud rather than picking the first hit.
    fits = []
    for b in (1000, 2000, 5000, 10000):
        scaled = fractions * (b + 1)
        tolerance = (b + 1) * 5e-7 + 1e-9
        if ((scaled - scaled.round()).abs() <= tolerance).all():
            fits.append(b)
    if len(fits) != 1:
        raise ValueError(
            f"Bootstrap draw count is not uniquely identified (candidates: "
            f"{fits}); inspect the source table before trusting any p-value floor."
        )
    return fits[0]


def holm(pvalues: pd.Series) -> pd.Series:
    """Holm-Bonferroni step-down adjusted p-values (controls FWER)."""
    order = pvalues.sort_values(kind="mergesort")
    n = len(order)
    adjusted, running = [], 0.0
    for rank, p in enumerate(order):
        running = max(running, (n - rank) * p)
        adjusted.append(min(running, 1.0))
    return pd.Series(adjusted, index=order.index).reindex(pvalues.index)


def benjamini_hochberg(pvalues: pd.Series) -> pd.Series:
    """Benjamini-Hochberg step-up adjusted p-values (controls FDR)."""
    order = pvalues.sort_values(kind="mergesort")
    n = len(order)
    adjusted, running = [], 1.0
    for rank in range(n - 1, -1, -1):
        running = min(running, n * order.iloc[rank] / (rank + 1))
        adjusted.append(min(running, 1.0))
    adjusted.reverse()
    return pd.Series(adjusted, index=order.index).reindex(pvalues.index)


def read_part5_reference_table() -> pd.DataFrame:
    """Return Experiment 1's paired-skill table, preferring the downloaded CSV.

    Both sources are read when available and compared. A mismatch means the
    download directory has drifted from the run it claims to represent, which
    is exactly the failure this project hit once before, so it aborts rather
    than silently preferring one.
    """
    from_csv = pd.read_csv(PART5_REF_CSV) if PART5_REF_CSV.exists() else None
    from_nb = parse_part5_reference_notebook()

    if from_csv is None:
        print(f"Experiment 1 source: {PART5_REF_NB.name} (no downloaded CSV found)")
        return from_nb

    key = ["split", "horizon", "model"]
    merged = from_csv.merge(from_nb, on=key, suffixes=("_csv", "_nb"))
    if len(merged) != len(from_csv) or len(merged) != len(from_nb):
        raise ValueError(
            f"Experiment 1 CSV has {len(from_csv)} rows and the notebook table "
            f"{len(from_nb)}, joining to {len(merged)}; they do not describe "
            "the same run."
        )
    drift = (
        merged.wql_skill_vs_naive_csv - merged.wql_skill_vs_naive_nb
    ).abs().max()
    # The notebook table is rounded to 6 decimals for display, so exact
    # equality is not available; anything beyond rounding is real drift.
    if drift > 1e-6:
        raise ValueError(
            f"Experiment 1 CSV and notebook disagree by up to {drift:.6g} on "
            "wql_skill_vs_naive. The download directory is stale or belongs "
            "to a different run."
        )
    print(
        f"Experiment 1 source: {PART5_REF_CSV.relative_to(ROOT)} "
        f"(cross-checked against {PART5_REF_NB.name}, max drift {drift:.2e})"
    )
    return from_csv


def parse_part5_reference_notebook() -> pd.DataFrame:
    notebook = json.loads(PART5_REF_NB.read_text(encoding="utf-8"))
    matches = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            html = output.get("data", {}).get("text/html")
            if not html:
                continue
            try:
                table = pd.read_html(io.StringIO("".join(html)))[0]
            except ValueError:
                continue
            if PART5_SIGNATURE.issubset(set(table.columns)):
                matches.append(table)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one Experiment 1 paired-skill table in "
            f"{PART5_REF_NB.name}, found {len(matches)}."
        )
    return matches[0]


def load_part5_reference() -> pd.DataFrame:
    table = read_part5_reference_table()
    b = infer_bootstrap_draws(table["bootstrap_nonpositive_fraction"])
    floor = 1.0 / (b + 1)
    # bootstrap_nonpositive_fraction is P(skill* <= 0), which IS the one-sided
    # p-value for H1: skill > 0. The opposite direction is its complement.
    p_beats = table["bootstrap_nonpositive_fraction"].clip(lower=floor, upper=1.0)
    p_loses = (1.0 - table["bootstrap_nonpositive_fraction"]).clip(
        lower=floor, upper=1.0
    )
    return pd.DataFrame({
        "source": "part5_reference",
        "split": table["split"],
        "horizon": table["horizon"],
        "challenger": table["model"],
        "baseline": "Naive",
        "metric": "wql",
        "effect": table["wql_skill_vs_naive"],
        "ci_lo": table["skill_lo"],
        "ci_hi": table["skill_hi"],
        "is_primary_endpoint": False,
        "p_beats": p_beats,
        "p_loses": p_loses,
        "bootstrap_draws": b,
    })


def load_part5_robust38() -> pd.DataFrame:
    table = pd.read_csv(PART5_ROBUST38_CSV)
    b = infer_bootstrap_draws(table["bootstrap_nonpositive_fraction"])
    floor = 1.0 / (b + 1)
    p_beats = table["bootstrap_nonpositive_fraction"].clip(lower=floor, upper=1.0)
    p_loses = (1.0 - table["bootstrap_nonpositive_fraction"]).clip(
        lower=floor, upper=1.0
    )
    return pd.DataFrame({
        "source": "part5_robust38",
        "split": table["split"],
        "horizon": table["horizon"],
        "challenger": table["model"],
        "baseline": "Naive",
        "metric": "wql",
        "effect": table["wql_skill_vs_naive"],
        "ci_lo": table["skill_lo"],
        "ci_hi": table["skill_hi"],
        "is_primary_endpoint": False,
        "p_beats": p_beats,
        "p_loses": p_loses,
        "bootstrap_draws": b,
    })


def load_part6a() -> pd.DataFrame:
    table = pd.read_csv(PART6A_CSV)
    # The raw file repeats a comparison once per reporting context (a row is
    # emitted both as part of the grid and, where applicable, flagged as the
    # primary endpoint). Counting those repeats as separate tests would inflate
    # the family size and make the correction look more forgiving than it is.
    key = ["metric", "challenger", "baseline", "split", "horizon"]
    primary = table.groupby(key)["is_primary_endpoint"].any()
    deduped = table.drop_duplicates(subset=key).set_index(key)
    deduped["is_primary_endpoint"] = primary
    deduped = deduped.reset_index()
    p_beats = deduped["p_skill_le_zero"].clip(lower=1e-4, upper=1.0)
    return pd.DataFrame({
        "source": "part6a_native_cov",
        "split": deduped["split"],
        "horizon": deduped["horizon"],
        "challenger": deduped["challenger"],
        "baseline": deduped["baseline"],
        "metric": deduped["metric"],
        "effect": deduped["skill"],
        "ci_lo": deduped["skill_lo"],
        "ci_hi": deduped["skill_hi"],
        "is_primary_endpoint": deduped["is_primary_endpoint"],
        # Present only in Experiment 2 runs from 2026-09-22 onward, which tag the
        # news-presence mechanism pairs at source. Older output has no such
        # rows, so defaulting to "ablation" keeps the historical families
        # identical rather than silently reshuffling them.
        "comparison_family": (
            deduped["comparison_family"] if "comparison_family" in deduped
            else "ablation"
        ),
        "p_beats": p_beats,
        "p_loses": (1.0 - deduped["p_skill_le_zero"]).clip(lower=1e-4, upper=1.0),
        "bootstrap_draws": pd.NA,
    })


# Families are declared here, ahead of results. Each entry maps a family label
# to a predicate over the pooled table.
FAMILIES = {
    "F1_part5_audit_vs_naive": lambda d: (
        (d.source == "part5_reference") & (d.split == "audit")
    ),
    "F2_part5_validation_vs_naive": lambda d: (
        (d.source == "part5_reference") & (d.split == "validation")
    ),
    "F3_part6a_wql_grid": lambda d: (
        (d.source == "part6a_native_cov") & (d.metric == "wql")
        & (d.comparison_family == "ablation")
    ),
    # Declared 2026-09-22, before the run that produces it. The news-presence
    # mechanism question is distinct from the original ablation grid, so it is
    # corrected separately rather than inflating F3 and retroactively weakening
    # results that were already reported.
    "F5_part6a_mechanism": lambda d: (
        (d.source == "part6a_native_cov") & (d.metric == "wql")
        & (d.comparison_family == "mechanism")
    ),
    # F2b pools both Experiment 1 splits into one family. Reported alongside F1/F2
    # because any result whose significance depends on which of these two
    # groupings is used is, by that fact, not a robust finding. Keeping both in
    # the output is what stops the favourable grouping from being chosen later.
    "F2b_part5_both_splits_pooled": lambda d: (d.source == "part5_reference"),
    "F4_part6a_wql_primary_only": lambda d: (
        (d.source == "part6a_native_cov") & (d.metric == "wql")
        & d.is_primary_endpoint
    ),
    "X1_part5_robust38_audit": lambda d: (
        (d.source == "part5_robust38") & (d.split == "audit")
    ),
}

# Families declared ahead of the run that produces them. Empty is expected
# until then and is reported, not treated as a loader bug.
FAMILIES_PENDING_DATA = {"F5_part6a_mechanism"}


def main() -> None:
    pooled = pd.concat(
        [load_part5_reference(), load_part5_robust38(), load_part6a()],
        ignore_index=True,
    )

    rows = []
    for family, predicate in FAMILIES.items():
        member = pooled[predicate(pooled)].copy()
        if member.empty:
            if family in FAMILIES_PENDING_DATA:
                print(
                    f"Family {family}: no rows yet — the Experiment 2 run that "
                    "produces them has not been executed. Declared in advance "
                    "and skipped, not silently dropped."
                )
                continue
            raise ValueError(f"Family {family} matched no rows; check the loaders.")
        member["family"] = family
        member["family_size"] = len(member)
        for direction in ("beats", "loses"):
            member[f"holm_{direction}"] = holm(member[f"p_{direction}"])
            member[f"bh_{direction}"] = benjamini_hochberg(member[f"p_{direction}"])
        rows.append(member)

    result = pd.concat(rows, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_CSV, index=False)

    pd.set_option("display.width", 200)
    for family in FAMILIES:
        member = result[result.family == family]
        n = len(member)
        if n == 0:
            continue  # already reported as pending above
        print(f"\n=== {family}  (n = {n} tests, alpha = {ALPHA}) ===")
        for direction, label in (("beats", "beats baseline"), ("loses", "loses to baseline")):
            raw = int((member[f"p_{direction}"] < ALPHA).sum())
            hol = int((member[f"holm_{direction}"] < ALPHA).sum())
            bh = int((member[f"bh_{direction}"] < ALPHA).sum())
            expected = ALPHA * n
            print(
                f"  {label:<20} raw {raw:>3}  "
                f"(chance ~{expected:.1f})   Holm {hol:>3}   BH {bh:>3}"
            )
        survivors = member[member["holm_beats"] < ALPHA]
        if not survivors.empty:
            print("  positive results surviving Holm:")
            print(
                survivors[[
                    "split", "horizon", "challenger", "baseline", "effect",
                    "ci_lo", "ci_hi", "p_beats", "holm_beats", "bh_beats",
                ]].to_string(index=False)
            )

    print(f"\nWrote {OUT_CSV.relative_to(ROOT)}  ({len(result)} rows)")


if __name__ == "__main__":
    main()
