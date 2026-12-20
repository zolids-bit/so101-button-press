"""Teleoperate the SO-101 follower while viewing both cameras in Rerun."""

import argparse
import json
import subprocess
import sys

from collect import PROJECT, load_setup, local_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, help="Stop after this many seconds; default: run until Ctrl+C")
    parser.add_argument("--plan", action="store_true", help="Print command without connecting hardware")
    args = parser.parse_args()
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")

    setup = load_setup()
    command = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_teleoperate",
        *(f"--robot.{key}={value}" for key, value in setup["follower"].items()),
        "--robot.cameras=" + json.dumps(setup["cameras"]),
        *(f"--teleop.{key}={value}" for key, value in setup["leader"].items()),
        f"--fps={setup['fps']}",
        "--display_data=true",
        "--display_mode=rerun",
    ]
    if args.duration is not None:
        command.append(f"--teleop_time_s={args.duration:g}")
    if args.plan:
        print("Arguments passed to LeRobot (no hardware opened):")
        print("\n".join(command))
        return 0

    print("Teleoperation with live wrist/front cameras. No dataset is recorded. Press Ctrl+C to stop.", flush=True)
    return subprocess.call(command, cwd=PROJECT, env=local_environment())


if __name__ == "__main__":
    raise SystemExit(main())
