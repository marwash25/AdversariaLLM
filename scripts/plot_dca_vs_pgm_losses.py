"""Compare concatenated DCA inner PGM losses with standalone PGM losses.

Usage:
    python scripts/plot_dca_vs_pgm_losses.py DCA.json PGM.json --output-dir DIRECTORY

Save a PNG plot, with a zoom after the first outer step when available.
Use --dca-run-index and --pgm-run-index to select runs in multi-run JSON files.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/paired-losses-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


PAIRS = [
    ("inner_discrete_values", "unfiltered_loss", "Unfiltered discrete loss"),
    ("inner_discrete_values_filtered", "loss", "Filtered discrete loss"),
    ("inner_continuous_values", "continuous_loss", "Continuous loss"),
]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dca_json", type=Path, help="DCA results JSON")
    parser.add_argument("pgm_json", type=Path, help="Standalone PGM results JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-name", default="inner_loss_comparison",
                        help="Output filename stem (default: inner_loss_comparison)")
    parser.add_argument("--dca-run-index", type=int, default=0)
    parser.add_argument("--pgm-run-index", type=int, default=0)
    args = parser.parse_args()

    dca = json.loads(args.dca_json.read_text())
    pgm = json.loads(args.pgm_json.read_text())
    assert dca["config"]["attack_params"]["optimizer"] == "dca"
    assert pgm["config"]["attack_params"]["optimizer"] == "pgm"
    assert dca["config"]["attack_params"]["dca_config"]["inner_solver"] == "pgm"
    dca_run = dca["runs"][args.dca_run_index]
    pgm_run = pgm["runs"][args.pgm_run_index]
    assert dca_run["original_prompt"] == pgm_run["original_prompt"], "Prompts must match"
    outer_steps = [
        step for step in dca_run["steps"] if step[PAIRS[0][0]]
    ]
    pgm_steps = pgm_run["steps"]
    lengths = [len(step[PAIRS[0][0]]) for step in outer_steps]
    assert outer_steps, "DCA run has no inner PGM traces"
    assert np.all(np.diff([step["step"] for step in outer_steps]) > 0)

    # Preserve every inner evaluation, including each outer step's initialization.
    # The concatenated index counts recorded values, rather than PGM updates.
    ends = np.cumsum(lengths)
    starts = np.r_[0, ends[:-1]]
    dca_x = np.arange(sum(lengths))
    pgm_x = np.array([step["step"] for step in pgm_steps])
    assert pgm_x[0] >= 0 and np.all(np.diff(pgm_x) > 0)
    last_x = max(dca_x[-1], pgm_x[-1])
    ncols = 2 if len(outer_steps) > 1 else 1
    first_mask = pgm_x < lengths[0]
    nonfinite_counts = [0, 0]
    dca_color, pgm_color = "#0072B2", "#D55E00"
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(3, ncols, figsize=(15 if ncols == 2 else 10, 11), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.81,
                        hspace=0.45, wspace=0.18)
    fig.suptitle("PGM loss comparison across DCA outer steps", fontsize=18, y=0.974)
    fig.text(0.5, 0.925,
             f"DCA: {args.dca_json.name} (run {args.dca_run_index})\n"
             f"PGM: {args.pgm_json.name} (run {args.pgm_run_index})",
             ha="center", fontsize=10, color="#444444", linespacing=1.5)
    fig.legend(handles=[
        Line2D([], [], color=dca_color, lw=1.6, linestyle="--", label="DCA inner PGM"),
        Line2D([], [], color=pgm_color, lw=1.6, label="Standalone PGM"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.912), ncol=2, frameon=False)
    fig.text(0.29 if ncols == 2 else 0.53, 0.855, "Full trajectory",
             ha="center", fontsize=13, weight="bold")
    if ncols == 2:
        zoom_title = (f"Outer step {outer_steps[1]['step']}: zoom" if len(outer_steps) == 2
                      else f"Outer steps {outer_steps[1]['step']}–{outer_steps[-1]['step']}: zoom")
        fig.text(0.77, 0.855, zoom_title, ha="center", fontsize=13, weight="bold")

    for row, (inner_key, pgm_key, label) in enumerate(PAIRS):
        assert [len(step[inner_key]) for step in outer_steps] == lengths
        dca_y = np.array([v for step in outer_steps for v in step[inner_key]], dtype=float)
        pgm_y = np.array([step[pgm_key] for step in pgm_steps], dtype=float)
        dca_finite, pgm_finite = np.isfinite(dca_y), np.isfinite(pgm_y)
        assert dca_finite.any() and pgm_finite.any(), f"No finite losses for {inner_key} or {pgm_key}"
        nonfinite_counts[0] += np.count_nonzero(~dca_finite)
        nonfinite_counts[1] += np.count_nonzero(~pgm_finite)
        dca_min, pgm_min = dca_y[dca_finite].min(), pgm_y[pgm_finite].min()
        first_dca, first_pgm = dca_y[pgm_x[first_mask]], pgm_y[first_mask]
        first_finite = np.isfinite(first_dca) & np.isfinite(first_pgm)
        first_difference = (np.max(np.abs(first_dca[first_finite] - first_pgm[first_finite]))
                            if first_finite.any() else float("nan"))
        first_exact = (np.array_equal(pgm_x[first_mask], np.arange(lengths[0]))
                       and np.array_equal(first_dca, first_pgm))
        print(f"{inner_key} vs {pgm_key}: "
              f"first-outer-step max absolute difference={first_difference:.9g} "
              f"({np.count_nonzero(first_finite)} finite pairs); "
              f"minima={dca_min:.9f} vs {pgm_min:.9f}; "
              f"last values={dca_y[-1]:.9f} vs {pgm_y[-1]:.9f}")

        for col, ax in enumerate(axes[row]):
            ax.plot(pgm_x, np.where(pgm_finite, pgm_y, np.nan),
                    color=pgm_color, lw=1.25, alpha=0.85)
            ax.plot(dca_x, np.where(dca_finite, dca_y, np.nan),
                    color=dca_color, lw=1.1, linestyle="--", alpha=0.95)
            ax.grid(alpha=0.2, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_ylabel(label)
            ax.set_title(f"{inner_key}  vs.  {pgm_key}", pad=12, fontsize=10)
            left_x = 0 if col == 0 else starts[1]
            ax.set_xlim(left_x, max(last_x, left_x + 1))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            for boundary in starts[1:]:
                if boundary >= left_x:
                    ax.axvline(boundary, color="#666666", lw=1, linestyle=":")
            label_stride = max(1, (len(outer_steps) + 7) // 8)
            for i, (step, start, end) in enumerate(zip(outer_steps, starts, ends)):
                if end <= left_x:
                    continue
                if i % 2:
                    ax.axvspan(start, end, color=dca_color, alpha=0.035)
                if i % label_stride == 0:
                    ax.text((start + end - 1) / 2, 0.97, f"Outer {step['step']}",
                            transform=ax.get_xaxis_transform(), ha="center", va="top",
                            fontsize=9, color="#444444")
            if col == 0:
                if first_exact:
                    ax.text(0.025, 0.07,
                            f"Outer step {outer_steps[0]['step']}: all {lengths[0]:,} values match exactly",
                            transform=ax.transAxes, fontsize=9,
                            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"})
            else:
                visible = np.concatenate([dca_y[(dca_x >= left_x) & dca_finite],
                                          pgm_y[(pgm_x >= left_x) & pgm_finite]])
                if visible.size:
                    padding = 0.08 * np.ptp(visible) or 0.05 * max(1, abs(visible[0]))
                    ax.set_ylim(visible.min() - padding, visible.max() + padding)
                ax.text(0.97, 0.76,
                        f"Overall min DCA: {dca_min:.4f}\nOverall min PGM: {pgm_min:.4f}",
                        transform=ax.transAxes, ha="right", va="center", fontsize=9,
                        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"})
            if row == len(PAIRS) - 1:
                ax.set_xlabel("Recorded-value index (DCA inner traces concatenated)")

    notes = [
        f"DCA: {len(outer_steps)} outer steps, {len(dca_x):,} values (each inner solve includes local step 0). "
        f"PGM: {len(pgm_x):,} values, steps {pgm_x[0]:,}–{pgm_x[-1]:,}.",
        "The x-axis counts recorded values, not optimizer updates. Raw losses are plotted without smoothing.",
    ]
    if any(nonfinite_counts):
        notes.append(f"Non-finite losses are gaps: DCA {nonfinite_counts[0]}, PGM {nonfinite_counts[1]} (across all three pairs).")
    if dca["config"]["attack_params"]["dca_config"]["hessian_upperbd"] != 0:
        notes.append("DCA inner traces are subproblem losses and may differ from the original objective plotted for PGM.")
    fig.text(0.08, 0.025, "\n".join(notes), fontsize=9, color="#444444", linespacing=1.6)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.output_name}.png"
    fig.savefig(output, dpi=180)
    print(f"Saved {output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
