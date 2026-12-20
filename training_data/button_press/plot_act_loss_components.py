"""Render retrospective ACT L1, KL, and total-objective checkpoint curves."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

from collect import PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.input_dir if args.input_dir.is_absolute() else PROJECT / args.input_dir
    manifest = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    if manifest.get("completed") is not True:
        parser.error("Checkpoint evaluation is incomplete")
    steps = manifest["checkpoint_steps"]
    with (source / "checkpoint_loss_components.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2 * len(steps):
        parser.error("Expected one train and validation measurement at every checkpoint")
    series = {}
    for split in ("train", "validation"):
        selected = sorted((row for row in rows if row["split"] == split), key=lambda row: int(row["checkpoint_step"]))
        if [int(row["checkpoint_step"]) for row in selected] != steps:
            parser.error(f"Missing or duplicated {split} checkpoint values")
        series[split] = selected
        for row in selected:
            l1 = float(row["reconstruction_l1"])
            kl = float(row["kl_divergence"])
            total = float(row["total_objective"])
            if not all(math.isfinite(v) and v >= 0 for v in (l1, kl, total)):
                parser.error("Metrics contain non-finite or negative values")
            if not math.isclose(total, l1 + manifest["kl_weight"] * kl, rel_tol=1e-9, abs_tol=1e-9):
                parser.error("Total objective does not equal L1 plus weighted KL")

    optional_dependencies = PROJECT / ".cache/report_plot_dependencies"
    if optional_dependencies.is_dir():
        sys.path.insert(0, str(optional_dependencies))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 9, "svg.fonttype": "none",
    })
    run_name = Path(manifest["run"]).name.removeprefix("act_").replace("_", " ")
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.87, bottom=0.13, hspace=0.32)
    fig.suptitle(f"ACT {run_name}: saved-checkpoint loss components", y=0.975, fontsize=14)
    fig.text(0.5, 0.925, "Retrospective evaluation on fixed episode samples; no training updates", ha="center", fontsize=9)
    components = (
        ("reconstruction_l1", "Reconstruction L1", "Normalized action L1"),
        ("kl_divergence", "KL divergence", "KL per sample"),
        ("total_objective", "Total objective = L1 + 10 KL", "Total objective"),
    )
    for ax, (key, title, ylabel) in zip(axes, components, strict=True):
        for split, color, marker, label in (
            ("train", "#1764A0", "o", "Training episodes"),
            ("validation", "#B85423", "s", "Held-out episodes"),
        ):
            values = [float(row[key]) for row in series[split]]
            ax.plot(steps, values, color=color, marker=marker, markersize=3,
                    linewidth=1.5, label=label)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="0.87", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="best", frameon=False)
    axes[-1].set_xlabel("Saved optimization step")
    fig.text(0.13, 0.045,
             f"{manifest['frames_per_episode']} equally spaced frames per episode; "
             "posterior-mean latent, dropout disabled; padded targets excluded.",
             fontsize=9, color="0.25")
    for extension in ("png", "svg"):
        fig.savefig(source / f"loss_components.{extension}", dpi=300, facecolor="white")
    plt.close(fig)
    caption = (
        f"Retrospective ACT loss components for {run_name} across all {len(steps)} saved checkpoints. "
        f"The dataset contributed {len(manifest['episode_split']['train'])} training and "
        f"{len(manifest['episode_split']['validation'])} held-out episodes, with "
        f"{manifest['frames_per_episode']} equally spaced frames from each episode held fixed across checkpoints. "
        "L1 is pooled over valid, non-padded normalized action elements; analytic KL to a standard Gaussian "
        "is summed across latent dimensions and averaged over sampled frames. "
        f"The total is L1 + {manifest['kl_weight']:g} KL. "
        "The VAE reconstruction uses the posterior-mean latent with dropout disabled. "
        "These are newly computed checkpoint diagnostics, not the original stochastic minibatch training logs; "
        "no model weights were updated.\n"
    )
    (source / "figure_caption.txt").write_text(caption, encoding="utf-8")
    print(f"Saved PNG, SVG and caption to {source}")


if __name__ == "__main__":
    main()
