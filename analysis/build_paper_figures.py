"""Generate the result figures from the source CSVs.

Why figures and not just tables
-------------------------------
The paper's two headline claims are claims about pattern, not about individual
values: every model-by-horizon estimate sits below zero, and the polarity
contrasts sit inside the pre-specified equivalence band while the news-presence
contrast clears it. Both read at a glance in a forest plot and have to be
assembled by hand from a table of 24 or 9 rows.

Why a generator
---------------
Same reason as every other tool here: numbers in this project have twice drifted
from the runs that produced them. These figures are rebuilt from the same CSVs
the tables are, so they cannot disagree with them, and


House style follows the scientific-figure-making conventions: top/right spines
off, frameless legends, the blue/green/red/neutral semantic palette, compact
font sizing (13-15pt on the canvas, ~8pt printed), thin axes (0.9) with a
faint grid, data lines 1.6-1.8 and markers 6.5, `tight_layout(pad=2)`.

Output: PNG at 600 dpi, no burnt-in titles (captions are set in the manuscript),
written to results/derived/figures/.

Usage:  python analysis/build_paper_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import logging
import struct

import matplotlib

matplotlib.use("Agg")  # headless: this runs in batch, never interactively
# Arial resolves first on every target machine; Helvetica is in the stack only
# for portability and its absence is not worth a warning per text object.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
V6 = ROOT / "results"
PART5 = V6 / "exp1_benchmark" / "v6_output"
PART5_LEGACY = V6 / "exp1_calibration_defect" / "v6_output"
PART6A = V6 / "exp2_covariate_ablation" / "v7_native_fusion"
LEADER = V6 / "derived"
PREFIX_NB = ROOT / "experiments" / "run_records" / "experiment_1_calibration_defect_executed.ipynb"
OUT = ROOT / "results" / "derived" / "figures"

DPI = 600

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#8BCF8B",
    "red_strong": "#B64342",
    "red_2": "#E9A6A1",
    "neutral": "#CFCECE",
    "grey_text": "#4D4D4D",
}

RCPARAMS = {
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 15,
    "axes.spines.right": False,
    "axes.spines.top": False,
    # Thin axes and a faint grid, as in recent ML papers: at the ~0.57x print
    # scale a 2pt spine prints at over 1pt and dominates the data.
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#333333",
    "axes.labelsize": 14,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.8,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.fontsize": 12,
    "legend.frameon": False,
    "savefig.facecolor": "white",
}

# Gate used throughout the paper; drawn as a band on the calibration figure.
GATE = (0.85, 0.95)
SESOI = 0.01
HORIZONS = (1, 5, 20)


def style() -> None:
    plt.rcParams.update(RCPARAMS)


def save(fig, name: str, tight: bool = True) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    # tight_layout ignores figure-level legends and so places axis labels
    # underneath them; figures that use one lay themselves out instead.
    if tight:
        fig.tight_layout(pad=2)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    # Report the dimensions of the file actually written. The canvas size is
    # not it: bbox_inches="tight" crops, so fig.get_size_inches() * DPI
    # overstates the real width by several percent.
    width, height = png_size(path)
    print(f"  wrote {path.relative_to(ROOT)}  ({width}x{height}px @ {DPI} dpi)")
    return path


def png_size(path: Path) -> tuple[int, int]:
    """Width and height from the PNG IHDR chunk, without needing Pillow."""
    header = path.read_bytes()[16:24]
    return struct.unpack(">II", header)


# ---------------------------------------------------------------------------
# Fig. 2: the calibration defect
# ---------------------------------------------------------------------------

def prefix_chronos() -> pd.DataFrame | None:
    """Chronos-2's own pre-fix coverage/width, from the archived notebook.

    Duplicated deliberately from `analysis/build_results_dump.py`'s parser of the
    same block: these three rows were never written to a CSV, and factoring the
    parser out would mean editing a verified generator. If the conclusion cell's
    format changes, both copies need the same fix.
    """
    if not PREFIX_NB.exists():
        return None
    notebook = json.loads(PREFIX_NB.read_text(encoding="utf-8"))
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            text = output.get("text") or (output.get("data") or {}).get("text/plain") or ""
            text = "".join(text) if isinstance(text, list) else str(text)
            if "PART 5 CONCLUSION" not in text or "coverage90" not in text:
                continue
            lines = text.splitlines()
            for i, line in enumerate(lines):
                if "coverage90" not in line or "interval_width_pct" not in line:
                    continue
                header = line.split()
                rows = []
                for follow in lines[i + 1:]:
                    cells = follow.split()
                    if len(cells) != len(header) or not cells[0].isdigit():
                        break
                    record = dict(zip(header, cells))
                    rows.append({
                        "horizon": int(record["horizon"]),
                        "coverage90": float(record["coverage90"]),
                        "interval_width_pct": float(record["interval_width_pct"]),
                    })
                if len(rows) == 3:
                    return pd.DataFrame(rows).sort_values("horizon")
    return None


def figure_calibration_defect() -> None:
    calib = pd.read_csv(PART5_LEGACY / "calibration_before_after.csv")
    naive = calib[calib.model == "Naive"].sort_values("horizon")
    chronos = prefix_chronos()
    if chronos is None:
        print("  SKIP calibration figure: could not parse the pre-fix notebook")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = list(HORIZONS)

    # -- left: coverage collapses for the baseline, stays flat for Chronos-2
    ax = axes[0]
    ax.axhspan(*GATE, color=PALETTE["neutral"], alpha=0.35, lw=0, zorder=0)
    ax.axhline(0.90, color=PALETTE["grey_text"], lw=1.2, ls=":", zorder=1)
    ax.plot(x, naive.coverage_before, "o-", color=PALETTE["red_strong"], lw=1.8,
            ms=6.5, label="Naive (flat-width intervals)", zorder=3)
    ax.plot(x, chronos.coverage90, "s-", color=PALETTE["blue_main"], lw=1.8,
            ms=6.5, label="Chronos-2", zorder=3)
    ax.set_xticks(x)
    ax.set_xlabel("Forecast horizon (trading days)")
    ax.set_ylabel("Empirical 90% coverage")
    ax.set_ylim(0.15, 1.0)
    ax.text(1, GATE[1] + 0.015, "calibration gate", ha="left", va="bottom",
            fontsize=11, color=PALETTE["grey_text"])
    ax.annotate("Chronos-2 misses the\ngate at D+1 and D+20",
                xy=(20, chronos.coverage90.iloc[-1]), xytext=(12.5, 0.62),
                fontsize=10.5, color=PALETTE["blue_main"], ha="center",
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0))
    ax.legend(loc="lower left", fontsize=11)

    # -- right: the actual defect. Width is flat where it should scale.
    ax = axes[1]
    ax.plot(x, naive.width_before, "o-", color=PALETTE["red_strong"], lw=1.8,
            ms=6.5, label="Naive (flat-width intervals)", zorder=3)
    ax.plot(x, chronos.interval_width_pct, "s-", color=PALETTE["blue_main"],
            lw=1.8, ms=6.5, label="Chronos-2", zorder=3)
    ax.set_xticks(x)
    ax.set_xlabel("Forecast horizon (trading days)")
    ax.set_ylabel("Mean 90% interval width")
    ax.set_ylim(0, 0.42)
    ax.annotate("width does not grow\nwith horizon",
                xy=(20, naive.width_before.iloc[-1]), xytext=(11.5, 0.17),
                fontsize=11, color=PALETTE["red_strong"], ha="center",
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))

    save(fig, "calibration_defect")


# ---------------------------------------------------------------------------
# Fig. 3: audit leaderboard
# ---------------------------------------------------------------------------

def figure_leaderboard() -> None:
    skill = pd.read_csv(PART5 / "chronos_paired_skill_ci.csv")
    audit = skill[skill.split == "audit"]
    mc = pd.read_csv(LEADER / "multiplicity_correction.csv")
    f1 = mc[mc.family == "F1_part5_audit_vs_naive"]
    holm = {(r.challenger, int(r.horizon)): bool(r.holm_loses < 0.05)
            for r in f1.itertuples()}

    order = list(audit[audit.horizon == 1].sort_values("wql_skill_vs_naive").model)
    classical = {"AutoARIMA", "AutoTheta", "SeasonalNaive5"}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        block = audit[audit.horizon == h].set_index("model").loc[order]
        ys = range(len(order))
        ax.axvline(0, color=PALETTE["grey_text"], lw=1.0, zorder=1)
        ax.grid(axis="y", visible=False)  # rows are categories, not values
        for y, model in zip(ys, order):
            row = block.loc[model]
            colour = PALETTE["red_strong"] if model in classical else PALETTE["blue_main"]
            survived = holm.get((model, h), False)
            ax.plot([row.skill_lo, row.skill_hi], [y, y], color=colour, lw=1.6,
                    solid_capstyle="round", zorder=2)
            ax.plot([row.wql_skill_vs_naive], [y], "o", ms=6.5, color=colour,
                    markerfacecolor=colour if survived else "white",
                    markeredgewidth=1.5, zorder=3)
        ax.set_yticks(list(ys))
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_xlabel("WQL skill vs Naive")
        ax.set_title(f"D+{h}", fontsize=15)
        ax.tick_params(axis="y", length=0)

    # SeasonalNaive5 at D+1 is an order of magnitude worse than the rest and
    # would flatten every other interval; clip and mark rather than rescale.
    axes[0].set_xlim(-0.14, 0.05)
    axes[1].set_xlim(-0.09, 0.03)
    axes[1].set_xticks([-0.08, -0.04, 0.0])  # default ticks collide at 15pt
    axes[2].set_xlim(-0.14, 0.05)
    for ax, h in zip(axes, HORIZONS):
        block = audit[audit.horizon == h].set_index("model")
        lo, hi = ax.get_xlim()
        span = hi - lo
        for y, model in enumerate(order):
            row = block.loc[model]
            colour = PALETTE["red_strong"] if model in classical else PALETTE["blue_main"]
            if row.skill_lo >= lo:
                continue
            # Off-scale to the left: draw an arrow at the boundary and print the
            # point estimate, so a clipped row still carries its number.
            ax.annotate("", xy=(lo, y), xytext=(lo + 0.09 * span, y),
                        arrowprops=dict(arrowstyle="-|>", lw=1.4, color=colour))
            if row.skill_hi < lo:
                # whole interval off-scale: the row is empty, label it in line
                ax.text(lo + 0.11 * span, y, f"{row.wql_skill_vs_naive:.2f}",
                        fontsize=10.5, color=colour, ha="left", va="center")
            else:
                # part of the interval is drawn: label just above the arrow
                # head, clear of the interval line itself
                ax.text(lo + 0.01 * span, y + 0.22, f"{row.wql_skill_vs_naive:.2f}",
                        fontsize=10.5, color=colour, ha="left", va="bottom")
    axes[0].set_yticklabels(order, fontsize=12)

    handles = [
        plt.Line2D([], [], color=PALETTE["blue_main"], marker="o", lw=1.6, ms=6.5,
                   label="Chronos-2 configuration"),
        plt.Line2D([], [], color=PALETTE["red_strong"], marker="o", lw=1.6, ms=6.5,
                   label="Classical baseline"),
        plt.Line2D([], [], color=PALETTE["grey_text"], marker="o", lw=0, ms=6.5,
                   markerfacecolor="white", markeredgewidth=1.5,
                   label="Does not survive Holm"),
    ]
    fig.subplots_adjust(left=0.17, right=0.99, top=0.90, bottom=0.31, wspace=0.10)
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.58, 0.0), ncol=3, fontsize=11.5)
    save(fig, "leaderboard_forest", tight=False)


# ---------------------------------------------------------------------------
# Fig. 4: the mechanism contrasts
# ---------------------------------------------------------------------------

def figure_mechanism() -> None:
    paired = pd.read_csv(PART6A / "native_covariate_paired_skill.csv")
    audit = paired[(paired.split == "audit") & (paired.metric == "wql")]

    # Narrative order, top to bottom: the contrast that carries the effect
    # first, then the two that are declared equivalent to it.
    contrasts = [
        ("Chronos-NewsActivity-ICL", "Chronos-U-ICL",
         "NewsActivity\nvs Unconditional"),
        ("Chronos-Sentiment-ICL", "Chronos-NewsActivity-ICL",
         "Sentiment\nvs NewsActivity"),
        ("Chronos-Fusion-ICL", "Chronos-NewsActivity-ICL",
         "Fusion\nvs NewsActivity"),
    ]

    rows = []
    for challenger, baseline, label in contrasts:
        for h in HORIZONS:
            match = audit[(audit.challenger == challenger)
                          & (audit.baseline == baseline)
                          & (audit.horizon == h)]
            assert len(match) == 1, (challenger, baseline, h, len(match))
            r = match.iloc[0]
            rows.append({"group": label, "horizon": h, "skill": r.skill,
                         "lo": r.skill_lo, "hi": r.skill_hi,
                         "verdict": r.equivalence_verdict})

    # Lay out top-down with a gap between groups, so y decreases as we go.
    gap = 0.9
    y_of, y = [], 0.0
    for i, _ in enumerate(rows):
        if i and i % len(HORIZONS) == 0:
            y -= gap
        y_of.append(y)
        y -= 1.0
    top, bottom = max(y_of), min(y_of)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axvspan(-SESOI, SESOI, color=PALETTE["neutral"], alpha=0.35, lw=0, zorder=0)
    ax.axvline(0, color=PALETTE["grey_text"], lw=1.0, zorder=1)
    ax.grid(axis="y", visible=False)

    for row, y in zip(rows, y_of):
        superior = row["verdict"] == "superior"
        colour = PALETTE["blue_main"] if superior else PALETTE["blue_secondary"]
        ax.plot([row["lo"], row["hi"]], [y, y], color=colour, lw=1.6,
                solid_capstyle="round", zorder=2)
        ax.plot([row["skill"]], [y], "o", ms=6.5, color=colour,
                markerfacecolor=colour if superior else "white",
                markeredgewidth=1.5, zorder=3)

    ax.set_yticks(y_of)
    ax.set_yticklabels([f"D+{r['horizon']}" for r in rows], fontsize=12)
    ax.tick_params(axis="y", length=0)

    # Group labels sit outside the tick labels, in axis-fraction x, so they
    # cannot collide with them however long the tick text gets.
    for i, (_, _, label) in enumerate(contrasts):
        block = y_of[i * len(HORIZONS):(i + 1) * len(HORIZONS)]
        ax.text(-0.175, sum(block) / len(block), label,
                transform=ax.get_yaxis_transform(), ha="center", va="center",
                fontsize=12.5, color=PALETTE["grey_text"], clip_on=False)
        if i:  # separator above every group but the first
            ax.axhline(max(block) + gap / 2, color=PALETTE["neutral"], lw=0.8,
                       zorder=0)

    ax.set_xlim(-0.030, 0.034)
    ax.set_ylim(bottom - 0.8, top + 0.8)
    ax.set_xlabel("WQL skill vs the contrast's own baseline")
    ax.text(0, top + 0.95, "equivalence band (SESOI $\\pm$0.01)", ha="center",
            va="bottom", fontsize=11, color=PALETTE["grey_text"])

    handles = [
        plt.Line2D([], [], color=PALETTE["blue_main"], marker="o", lw=1.6, ms=6.5,
                   label="Superior: clears the band"),
        plt.Line2D([], [], color=PALETTE["blue_secondary"], marker="o", lw=1.6,
                   ms=6.5, markerfacecolor="white", markeredgewidth=1.5,
                   label="Not superior"),
    ]
    # below the x-axis label, not on top of it
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.25),
              ncol=2, fontsize=11.5)
    save(fig, "mechanism_forest")


def main() -> None:
    style()
    print("building manuscript figures")
    figure_calibration_defect()
    figure_leaderboard()
    figure_mechanism()


if __name__ == "__main__":
    main()
