"""Record and clear independently numbered button-press demonstrations."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from collect import PROJECT, TASKS, check_dataset, load_setup, local_environment, recording_arguments, run_module, saved_info

SLOTS_ROOT = PROJECT / "recordings/button_press_individual"


def episode_numbers(value):
    if not re.fullmatch(r"\d+(,\d+)*", value):
        raise argparse.ArgumentTypeError("Use comma-separated numbers, for example 4,5")
    numbers = [int(item) for item in value.split(",")]
    if len(set(numbers)) != len(numbers):
        raise argparse.ArgumentTypeError("Each episode number may appear only once")
    return numbers


def slot_root(session, number):
    session_root = SLOTS_ROOT / session
    if session_root.is_symlink() or SLOTS_ROOT.is_symlink():
        raise ValueError("Numbered slot storage may not be a linked directory")
    return session_root / f"episode-{number:04d}"


def slot_repo_id(session, number):
    return f"local/button_press_{session}_slot_{number:04d}"


def validate_slot(root):
    info = saved_info(root)
    if info["total_episodes"] != 1:
        raise ValueError(f"Expected one saved demonstration in {root}; found {info['total_episodes']}")
    return info


def view_slot(session, number):
    root = slot_root(session, number)
    validate_slot(root)
    repo_id = slot_repo_id(session, number)
    output = PROJECT / "outputs/episode_reviews"
    output.mkdir(parents=True, exist_ok=True)
    code = run_module("lerobot.scripts.lerobot_dataset_viz", [
        "--repo-id", repo_id, "--root", str(root), "--episode-index", "0",
        "--num-workers", "0", "--save", "1", "--output-dir", str(output),
        "--display-compressed-images",
    ])
    if code:
        return code
    rrd = output / f"{repo_id.replace('/', '_')}_episode_0.rrd"
    if not rrd.is_file() or rrd.stat().st_size == 0:
        raise ValueError(f"Missing exported Rerun file: {rrd}")
    viewer = Path(sys.executable).parent / "rerun.exe"
    print(f"Opening slot {number} in Rerun. Close the viewer to return to PowerShell.", flush=True)
    return subprocess.call([str(viewer), "--new", str(rrd)], cwd=PROJECT, env=local_environment())


def clear_slot(session, number):
    root = slot_root(session, number)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"No ordinary slot folder to clear: {root}")
    expected = (SLOTS_ROOT / session).resolve()
    if root.resolve().parent != expected:
        raise ValueError("Slot path escaped the session directory")
    if any(item.is_symlink() for item in root.rglob("*")):
        raise ValueError("Slot contains a linked path; clear it manually")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archive = SLOTS_ROOT / "_archive" / session / stamp / root.name
    archive.parent.mkdir(parents=True, exist_ok=False)
    shutil.move(str(root), str(archive))
    print(f"Cleared slot {number}. Previous data archived at {archive}")
    rrd = PROJECT / "outputs/episode_reviews" / f"{slot_repo_id(session, number).replace('/', '_')}_episode_0.rrd"
    if rrd.is_file():
        shutil.move(str(rrd), str(archive.parent / rrd.name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["record", "clear", "list", "view", "plan", "build"])
    parser.add_argument("--target", choices=TASKS, default="green")
    parser.add_argument("--session", default="green_v1")
    parser.add_argument("--episodes", type=episode_numbers, help="Slot numbers, e.g. 4,5")
    args = parser.parse_args()
    if (
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.session)
        or args.session in {"con", "prn", "aux", "nul", "_archive", *[f"com{i}" for i in range(10)], *[f"lpt{i}" for i in range(10)]}
    ):
        parser.error("Invalid --session; use lowercase letters, digits, hyphens, or underscores")
    if args.action not in {"list", "build"} and not args.episodes:
        parser.error("Specify --episodes, for example --episodes 4,5")
    if args.action == "view" and len(args.episodes) != 1:
        parser.error("View one episode number at a time")
    if args.action in {"list", "build"}:
        session_root = SLOTS_ROOT / args.session
        found = []
        if session_root.is_symlink():
            raise ValueError("Numbered slot storage may not be a linked directory")
        for root in sorted(session_root.glob("episode-*")):
            if root.is_dir():
                if root.is_symlink():
                    raise ValueError(f"Linked slot is not supported: {root}")
                info = validate_slot(root)
                print(f"{root.name}: {info['total_frames']} frames, {root}")
                found.append(root)
        if not found:
            print(f"No active numbered slots in {session_root}")
            return 0 if args.action == "list" else 1
        if args.action == "list":
            return 0
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        merged = PROJECT / "recordings/button_press_individual_mergedtraining" / args.session / stamp
        merged_repo_id = f"local/button_press_{args.session}_merged_{stamp}"
        source_numbers = [int(root.name.split("-")[1]) for root in found]
        arguments = [
            f"--new_repo_id={merged_repo_id}", f"--new_root={merged}",
            "--operation.type=merge",
            "--operation.repo_ids=" + json.dumps([slot_repo_id(args.session, n) for n in source_numbers]),
            "--operation.roots=" + json.dumps([str(root) for root in found]),
        ]
        print(f"Building training dataset from slots {source_numbers} at {merged}", flush=True)
        code = run_module("lerobot.scripts.lerobot_edit_dataset", arguments)
        if code:
            return code
        check_dataset(merged)
        (merged / "slot_map.json").write_text(
            json.dumps({"merged_episode_to_slot": dict(enumerate(source_numbers))}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Built {merged_repo_id}. Merged episode numbers are contiguous; see slot_map.json.")
        return 0
    if args.action == "clear":
        for number in args.episodes:
            clear_slot(args.session, number)
        return 0
    if args.action == "view":
        return view_slot(args.session, args.episodes[0])

    setup = load_setup()
    task = TASKS[args.target]
    for number in args.episodes:
        if slot_root(args.session, number).exists():
            raise ValueError(f"Slot {number} already exists. Clear it first or choose another number.")
    if args.action == "plan":
        for number in args.episodes:
            root = slot_root(args.session, number)
            print(f"Slot {number}: {root}")
            print("  task:", task)
            print("  args:", recording_arguments(setup, root, slot_repo_id(args.session, number), task, 1, False))
        return 0

    from serial.tools import list_ports
    ports = {port.device.upper() for port in list_ports.comports()}
    for arm in (setup["follower"], setup["leader"]):
        if arm["port"].upper() not in ports:
            raise ValueError(f"Missing {arm['port']}; check the arm cable and setup.json")
    for number in args.episodes:
        root = slot_root(args.session, number)
        print(f"\nPreparing slot {number}: {task}", flush=True)
        input("Set the follower and leader to the start pose, then press Enter to connect and record: ")
        print(f"Wait for 'Recording episode 0' from LeRobot. This is logical slot {number}.", flush=True)
        code = run_module("lerobot.scripts.lerobot_record", recording_arguments(
            setup, root, slot_repo_id(args.session, number), task, 1, False
        ))
        if code:
            print(f"Recording slot {number} exited with code {code}; inspect/clear it before retrying.", file=sys.stderr)
            return code
        validate_slot(root)
        check_dataset(root)
        print(f"Slot {number} saved. Reset the scene before the next prompt.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, EOFError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
