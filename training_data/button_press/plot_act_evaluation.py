"""Export a report figure from measured retrospective checkpoint metrics."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

from collect import PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Evaluation report directory under outputs/reports/")
    args = parser.parse_args()
    source = args.input_dir if args.input_dir.is_absolute() else PROJECT / args.input_dir
    manifest = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    if manifest.get("completed") is not True:
        parser.error("Evaluation is incomplete; wait for the evaluator to finish")
    with (source / "checkpoint_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    steps = [item["step"] for item in manifest["checkpoints"]]
    series = {}
    for split in ("train", "validation"):
        selected = sorted((row for row in rows if row["split"] == split), key=lambda row: int(row["checkpoint_step"]))
        if [int(row["checkpoint_step"]) for row in selected] != steps:
            parser.error(f"Missing or duplicated measurements for {split}")
        values = [float(row["normalized_action_l1"]) for row in selected]
        if not all(math.isfinite(value) and value >= 0 for value in values):
            parser.error("The metrics contain invalid loss values")
        series[split] = values

    # Plotting dependencies are isolated from the LeRobot environment.
    optional_dependencies = PROJECT / ".cache/report_plot_dependencies"
    if optional_dependencies.is_dir():
        sys.path.insert(0, str(optional_dependencies))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 9,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8, "svg.fonttype": "none",
    })
    run_name = Path(manifest["run"]).name.replace("act_", "").replace("_", " ")
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.81, bottom=0.27)
    fig.suptitle(f"ACT {run_name}: retrospective checkpoint evaluation", y=0.96)
    fig.text(0.5, 0.90, "Fixed samples from the original episode split; no weight updates", ha="center", fontsize=8.5)
    for split, color, marker, name in (
        ("train", "#1764A0", "o", "Training subset"),
        ("validation", "#B85423", "s", "Validation subset"),
    ):
        episodes = len(manifest["episode_split"][split])
        samples = len(manifest["sample_indices"][split])
        ax.plot(steps, series[split], color=color, marker=marker, linewidth=1.6,
                markersize=4, label=f"{name} ({episodes} episodes; {samples} frames)")
    ax.set_xlabel("Saved optimization step")
    ax.set_ylabel("Normalized action MAE (L1; dimensionless)")
    ax.set_xticks(steps)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="0.86", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=False)
    note = (
        f"{manifest['frames_per_episode']} equally spaced frames per episode; padded action targets excluded.\n"
        "Both curves use evaluation mode with a zero latent vector and saved normalization.\n"
        "These measurements do not reconstruct the original minibatch training-loss history."
    )
    fig.text(0.12, 0.06, note, fontsize=8, color="0.25", linespacing=1.5)
    for extension in ("png", "svg"):
        fig.savefig(source / f"checkpoint_l1.{extension}", dpi=300, facecolor="white")
    plt.close(fig)
    caption = (
        f"Retrospective normalized action mean absolute error for the saved ACT {run_name} checkpoints "
        f"at optimization steps {steps[0]}–{steps[-1]}. The original episode-level split was preserved "
        f"({len(manifest['episode_split']['train'])} training episodes and "
        f"{len(manifest['episode_split']['validation'])} validation episodes). "
        f"{manifest['frames_per_episode']} equally spaced frames per episode were evaluated at every "
        "checkpoint, using the checkpoint's saved normalization, a zero latent vector, disabled dropout, "
        "and no weight updates. MAE was aggregated over valid, non-padded action elements. Both curves "
        "were recomputed in evaluation mode; they are not the original stochastic L1-plus-KL training "
        "losses and do not measure physical button-press success.\n"
    )
    (source / "figure_caption.txt").write_text(caption, encoding="utf-8")
    print(f"Saved PNG, SVG and figure caption in {source}")


if __name__ == "__main__":
    main()
