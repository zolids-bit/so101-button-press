"""Launch a trained color-specific ACT policy on the local SO-101 follower."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from collect import PROJECT, TASKS, load_setup, local_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--color", choices=("green", "red"), required=True)
    parser.add_argument("--policy-path", type=Path, required=True, help="Explicit model checkpoint directory under outputs/models/")
    parser.add_argument("--duration", type=float, default=15, help="Seconds per /start segment")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--front-index", type=int, help="Override the front camera's OpenCV index")
    parser.add_argument("--wrist-index", type=int, help="Override the wrist camera's OpenCV index")
    parser.add_argument("--plan", action="store_true", help="Print arguments without connecting hardware")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be positive")

    setup = load_setup()
    cameras = setup["cameras"]
    for role, index in (("front", args.front_index), ("wrist", args.wrist_index)):
        if index is not None:
            if index < 0:
                parser.error(f"--{role}-index must be nonnegative")
            if role not in cameras:
                parser.error(f"No {role} camera is configured in setup.json")
            cameras[role]["index_or_path"] = index
    front, wrist = cameras.get("front"), cameras.get("wrist")
    if front and wrist and front["index_or_path"] == wrist["index_or_path"]:
        parser.error("Front and wrist cameras must use different indexes")
    model = args.policy_path
    if not model.is_absolute():
        model = PROJECT / model
    model = model.resolve()
    if not args.plan and not model.is_dir():
        parser.error(f"No trained model at {model}. Finish training or pass --policy-path.")

    follower = setup["follower"]
    command = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_rollout",
        "--strategy.type=base",
        "--interactive=true",
        f"--duration={args.duration:g}",
        f"--fps={setup['fps']}",
        *(f"--robot.{key}={value}" for key, value in follower.items()),
        "--robot.cameras=" + json.dumps(cameras),
        f"--policy.path={model}",
        f"--task={TASKS[args.color]}",
        # The complete backbone is already in model.safetensors. Avoid a redundant
        # torchvision download while constructing ACT for checkpoint loading.
        "--policy.pretrained_backbone_weights=null",
        f"--device={args.device}",
        "--display_data=true",
        "--display_mode=rerun",
    ]
    if args.plan:
        print("Model exists:", model.is_dir())
        print("Arguments passed to LeRobot (no hardware opened):")
        print("\n".join(command))
        return 0
    env = local_environment()
    env["TORCH_HOME"] = str(PROJECT / ".cache/torch")
    return subprocess.call(command, cwd=PROJECT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
