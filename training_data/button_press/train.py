"""Launch ACT training for a local dataset or any recorded button-press session."""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from collect import PROJECT, check_dataset


TIMESTAMP = re.compile(r"\d{8}_\d{6}_\d{6}")
MERGED_ROOTS = {
    "individual": PROJECT / "recordings/button_press_individual_mergedtraining",
    "continuous": PROJECT / "recordings/button_press_continuous_mergedtraining",
}


def newest_merge(session: str, source: str) -> tuple[Path, str]:
    directory = MERGED_ROOTS[source] / session
    if not directory.is_dir():
        raise ValueError(f"No prepared {source} dataset for {session}: {directory}")
    for root in sorted(directory.iterdir(), reverse=True):
        if not root.is_dir() or root.is_symlink() or not TIMESTAMP.fullmatch(root.name):
            continue
        try:
            check_dataset(root)
            slot_map = root / "slot_map.json"
            if source == "individual" and slot_map.is_file():
                mapping = json.loads(slot_map.read_text(encoding="utf-8"))
                info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
                if len(mapping["merged_episode_to_slot"]) != info["total_episodes"]:
                    raise ValueError("Episode count differs from slot_map.json")
        except PermissionError:
            raise
        except (ValueError, OSError, KeyError) as error:
            print(f"Skipping incomplete dataset {root}: {error}", flush=True)
            continue
        suffix = "merged" if source == "individual" else "continuous_merged"
        return root, f"local/button_press_{session}_{suffix}_{root.name}"
    raise ValueError(f"No complete {source} merge found for {session}. Build or merge the recordings first.")


def resolve_dataset(args) -> tuple[Path, str, str]:
    if args.dataset_root is not None:
        if not args.repo_id:
            raise ValueError("Supply --repo-id with --dataset-root")
        root = args.dataset_root
        if not root.is_absolute():
            root = PROJECT / root
        root = root.resolve()
        check_dataset(root)
        name = args.repo_id.rsplit("/", 1)[-1]
        return root, args.repo_id, f"act_{name}"

    session = args.session or args.continuous_session
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", session):
        raise ValueError("Session names use lowercase letters, digits, underscores, and hyphens")
    source = args.source
    if args.continuous_session:
        source = "continuous-raw"
    if source == "continuous-raw":
        root = PROJECT / "recordings/button_press_continuous" / session
        check_dataset(root)
        repo_id = f"local/button_press_{session}"
        name = f"act_{session}_raw"
        if args.continuous_session:
            name = f"act_{session}"
    else:
        root, repo_id = newest_merge(session, source)
        name = f"act_{session}"
        if source == "individual":
            name += "_individual"
    return root, args.repo_id or repo_id, name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--session", help="Recorded session or prepared collection name, such as green_v2")
    selection.add_argument("--dataset-root", type=Path, help="Explicit local LeRobot dataset directory")
    selection.add_argument("--continuous-session", help=argparse.SUPPRESS)
    parser.add_argument(
        "--source", choices=("individual", "continuous", "continuous-raw"), default="individual",
        help="Prepared individual merge, prepared continuous merge, or raw continuous session",
    )
    parser.add_argument("--repo-id", help="Dataset ID; required with --dataset-root, otherwise derived from the session")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--epochs", type=float, default=9.0, help="Training passes after validation holdout; default 9")
    budget.add_argument("--steps", type=int, help="Override the epoch budget with a fixed step count")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-split", type=float, default=0.2, help="Episode fraction held out for validation; default 0.2")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Training device; default cuda")
    parser.add_argument(
        "--mixed-precision", choices=("no", "fp16", "bf16"),
        help="Default: bf16 on CUDA, no on CPU",
    )
    parser.add_argument("--output-dir", type=Path, help="Model output directory; defaults to outputs/models/<collection>")
    parser.add_argument("--plan", action="store_true", help="Print the training command")
    args = parser.parse_args()
    if not math.isfinite(args.epochs) or args.epochs <= 0 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be finite and positive")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if not math.isfinite(args.eval_split) or not 0 <= args.eval_split < 1:
        parser.error("--eval-split must be between 0 (inclusive) and 1 (exclusive)")
    precision = args.mixed_precision or ("bf16" if args.device == "cuda" else "no")
    if args.device == "cpu" and precision == "fp16":
        parser.error("--mixed-precision fp16 requires an accelerator; use no or bf16 on CPU")
    try:
        dataset_root, repo_id, name = resolve_dataset(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    output = args.output_dir or PROJECT / "outputs/models" / name
    if not output.is_absolute():
        output = PROJECT / output
    output = output.resolve()
    if output.is_dir() and any(output.iterdir()):
        parser.error(f"Output already contains a run: {output}. Choose another --output-dir or resume it.")

    command = [
        sys.executable,
        str(PROJECT / "training_data/button_press/train_act.py"),
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset_root}",
        f"--dataset.eval_split={args.eval_split:g}",
        "--policy.type=act",
        f"--policy.device={args.device}",
        "--policy.push_to_hub=false",
        f"--output_dir={output}",
        f"--job_name={output.name}",
        f"--steps={args.steps}" if args.steps is not None else f"--epochs={args.epochs:g}",
        f"--batch_size={args.batch_size}",
        "--num_workers=0",
        f"--accelerator.mixed_precision={precision}",
        "--save_freq=250",
        "--eval_steps=500",
        "--env_eval_freq=0",
        "--trackio.enable=false",
    ]
    print(f"Dataset: {dataset_root} ({repo_id})", flush=True)
    print(f"ACT output: {output}", flush=True)
    if args.plan:
        print("Training command:")
        print("\n".join(command))
        return 0
    return subprocess.call(command, cwd=PROJECT)


if __name__ == "__main__":
    raise SystemExit(main())
