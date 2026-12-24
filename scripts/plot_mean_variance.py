"""Reproduce the PGM curves averaged over jobs 0–4, with sample SD bands.

Without arguments, use multirun/2026-12-18/11-35-07 and save its original plots.
For GCG loss means and variances, pass --mode gcg --results SEED0 SEED1 SEED2
and --output-dir DIRECTORY. All variances use ddof=1 (sample variance).
Each invocation saves only the selected mode's PNG plot and CSV statistics.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "multirun/2026-12-18/11-35-07"
PGM_FIELDS = ("unfiltered_loss", "loss", "continuous_loss", "duality_gaps")


def results_from_jobs(base, jobs):
    results = []
    for job in jobs:
        lines = (base / str(job) / "run_attacks.log").read_text().splitlines()
        paths = [line.split("Attack logged to ", 1)[1] for line in lines if "Attack logged to " in line]
        assert len(paths) == 1, f"Expected one results file for job {job}"
        results.append(Path(paths[0]))
    return results


def load_curves(paths, fields, seed_key):
    assert len(paths) >= 2, "Sample variance requires at least two seeds"
    curves, seeds = [], []
    for i, path in enumerate(paths):
        data = json.loads(path.read_text())
        runs = data["runs"]
        assert len(runs) == 1
        steps = runs[0]["steps"]
        iterations = np.array([step["step"] for step in steps])
        if i == 0:
            x = iterations
            prompt = runs[0]["original_prompt"]
            assert np.array_equal(x, np.arange(len(x)))
        else:
            assert np.array_equal(x, iterations), "Iterations must align across seeds"
            assert runs[0]["original_prompt"] == prompt, "Prompts must match across seeds"
        seeds.append(data["config"]["attack_params"][seed_key])
        curves.append([[step[field] for field in fields] for step in steps])
    assert len(set(seeds)) == len(seeds), "Results must have distinct seeds"
    values = np.asarray(curves, dtype=float)
    assert np.isfinite(values).all()
    return x, values, seeds


def write_stats(path, x, fields, n_seeds, means, variances, stds):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "n_seeds"] + [f"{field}_{stat}" for field in fields for stat in ("mean", "sample_variance", "sample_std")])
        for i, step in enumerate(x):
            writer.writerow([int(step), n_seeds] + [stat[i, j] for j in range(len(fields)) for stat in (means, variances, stds)])


def plot_pgm(x, means, stds, seeds):
    fig, (ax_obj, ax_gap, ax_gap_zoom) = plt.subplots(3, 1, figsize=(8, 9))
    ax_obj.sharex(ax_gap)
    ax_obj.tick_params(labelbottom=False)
    labels = (r"Discrete $F(x^t)$", r"Filtered Discrete $F(\tilde{x}^t)$", r"Lovasz $f_L(X^t)$", "Duality gap")
    colors = ("tab:blue", "tab:orange", "tab:green", "black")
    markers = ("o", "x", "s", "^")
    for j, (label, color, marker) in enumerate(zip(labels, colors, markers)):
        ax = ax_obj if j < 3 else ax_gap
        if j < 3:
            ax.fill_between(x, means[:, j] - stds[:, j], means[:, j] + stds[:, j], color=color, alpha=0.18, linewidth=0)
            ax.plot(x, means[:, j], label=label, color=color, linewidth=1.4, marker=marker, markersize=3, markevery=160)
        else:
            for gap_ax, mask in ((ax_gap, x >= 0), (ax_gap_zoom, x >= 200)):
                gap_ax.plot(x[mask], means[mask, j], label="Mean duality gap", color="black", linewidth=1.4)
                gap_ax.fill_between(x[mask], means[mask, j] - stds[mask, j], means[mask, j] + stds[mask, j], color="tab:blue", alpha=0.35, linewidth=0, label="±1 sample SD")
                gap_ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
                gap_ax.set_ylabel("Duality gap")
                gap_ax.set_xlabel("PGM iteration")
                gap_ax.legend(loc="upper right")

    ax_obj.set_ylabel("Objective")
    ax_obj.legend(loc="best")
    ax_gap_zoom.set_title(f"Duality gap: zoom on iterations 200–{x[-1]}", fontsize=11)
    for ax in (ax_obj, ax_gap, ax_gap_zoom):
        ax.grid(True, alpha=0.3)
    seed_text = ", ".join(map(str, seeds))
    fig.suptitle(f"PGM objective values and duality gap\nMean ± 1 sample SD across {len(seeds)} seeds ({seed_text})")
    fig.tight_layout()
    return fig


def plot_gcg(x, values, means, variances, stds, seeds):
    fig, (ax_loss, ax_var) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    for seed, curve in zip(seeds, values):
        ax_loss.plot(x, curve[:, 0], linewidth=0.9, alpha=0.6, label=f"Seed {seed}")
    ax_loss.fill_between(
        x, means[:, 0] - stds[:, 0], means[:, 0] + stds[:, 0],
        color="tab:blue", alpha=0.18, linewidth=0, label="±1 sample SD"
    )
    ax_loss.plot(x, means[:, 0], color="black", linewidth=1.8, label="Mean loss")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(loc="upper right", ncol=2)
    ax_loss.set_title("Mean loss with sample standard deviation", fontsize=11)
    ax_var.plot(x, variances[:, 0], color="tab:purple", linewidth=1.5)
    ax_var.fill_between(x, 0, variances[:, 0], color="tab:purple", alpha=0.12)
    ax_var.set_ylabel("Sample variance")
    ax_var.set_xlabel("GCG step")
    ax_var.set_ylim(bottom=0)
    ax_var.set_title("Loss variance across seeds (ddof=1)", fontsize=11)
    for ax in (ax_loss, ax_var):
        ax.set_xlim(x[0], x[-1])
        ax.grid(True, alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    seed_text = ", ".join(map(str, seeds))
    fig.suptitle(f"GCG loss: mean and variance across seeds {seed_text}", fontsize=14)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pgm", "gcg"), default="pgm")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE,
                        help="Multirun directory for job logs and default output location")
    parser.add_argument("--jobs", nargs="+", type=int, default=list(range(5)),
                        help="Job directories to read when --results is omitted (default: 0–4)")
    parser.add_argument("--results", nargs="+", type=Path,
                        help="Explicit results JSON files, overriding job-log lookup")
    parser.add_argument("--output-dir", type=Path, help="Defaults to --base-dir")
    args = parser.parse_args()

    paths = args.results if args.results is not None else results_from_jobs(args.base_dir, args.jobs)
    fields = PGM_FIELDS if args.mode == "pgm" else ("loss",)
    seed_key = "vocab_order_seed" if args.mode == "pgm" else "seed"
    x, values, seeds = load_curves(paths, fields, seed_key)
    means = values.mean(axis=0)
    variances = values.var(axis=0, ddof=1)
    stds = np.sqrt(variances)
    if args.mode == "pgm":
        fig = plot_pgm(x, means, stds, seeds)
        plot_name, stats_name = "pgm_curves_mean_std", "pgm_curves_seed_stats"
    else:
        fig = plot_gcg(x, values, means, variances, stds, seeds)
        plot_name, stats_name = "gcg_loss_mean_variance", "gcg_loss_seed_stats"

    output_dir = args.output_dir if args.output_dir is not None else args.base_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = output_dir / f"{stats_name}.csv"
    write_stats(stats_path, x, fields, len(seeds), means, variances, stds)
    output = output_dir / f"{plot_name}.png"
    fig.savefig(output, dpi=200)
    print(output)
    plt.close(fig)
    print(stats_path)
    for seed, path in zip(seeds, paths):
        print(f"{seed_key}={seed}: {path}")
    print(f"Verified {values.shape[0]} seeds × {values.shape[1]} aligned iterations × {values.shape[2]} metrics; all values finite.")


if __name__ == "__main__":
    main()
