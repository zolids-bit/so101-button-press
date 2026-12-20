"""Local SO-101 button demonstrations; use this project's .venv Python."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from datetime import datetime, timedelta, timezone

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
CONTINUOUS_ROOT = PROJECT / "recordings/button_press_continuous"
CONTINUOUS_MERGED_ROOT = PROJECT / "recordings/button_press_continuous_mergedtraining"
TASKS = {
    "either": "Press either the red or the green button once, then withdraw.",
    "red": "Press the red button once, then withdraw.",
    "green": "Press the green button once, then withdraw.",
}


def load_setup():
    path = HERE / "setup.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Copy setup.example.json to setup.json and enter this laptop's device settings."
        )
    setup = json.loads(path.read_text(encoding="utf-8"))
    for role in ("follower", "leader"):
        arm = setup[role]
        for key in ("port", "id"):
            value = arm[key]
            if not isinstance(value, str) or not value or value.startswith("<"):
                raise ValueError(f"Set {role}.{key} in {path} before using the robot.")
    return setup


def local_environment():
    # Keep the dataset cache writable; retain the existing arm calibration paths.
    env = os.environ.copy()
    cache = PROJECT / ".cache"
    search_paths = [str(Path(sys.executable).parent)]
    ffmpeg_bin = cache / "ffmpeg/bin"
    if (ffmpeg_bin / "ffmpeg.exe").is_file():
        search_paths.append(str(ffmpeg_bin))
    env["PATH"] = os.pathsep.join([*search_paths, env.get("PATH", "")])
    env["HF_DATASETS_CACHE"] = str(cache / "huggingface/datasets")
    return env


def run_module(module, arguments):
    return subprocess.call(
        [sys.executable, "-m", module, *arguments],
        cwd=PROJECT,
        env=local_environment(),
    )


def recording_arguments(setup, root, repo_id, task, episodes, resume):
    arguments = []
    for prefix, arm in (("robot", setup["follower"]), ("teleop", setup["leader"])):
        arguments.extend(f"--{prefix}.{key}={value}" for key, value in arm.items())
    arguments += [
        "--robot.cameras=" + json.dumps(setup["cameras"]),
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={root}",
        f"--dataset.single_task={task}",
        f"--dataset.num_episodes={episodes}",
        f"--dataset.fps={setup['fps']}",
        f"--dataset.episode_time_s={setup['episode_time_s']}",
        f"--dataset.reset_time_s={setup['reset_time_s']}",
        "--dataset.push_to_hub=false",
        "--dataset.no_stamp=true",
        "--dataset.streaming_encoding=true",
        "--dataset.encoder_threads=2",
        "--dataset.rgb_encoder.vcodec=h264",
        "--display_data=true",
        "--display_mode=rerun",
        f"--resume={str(resume).lower()}",
    ]
    return arguments


def saved_info(root):
    info_file = root / "meta/info.json"
    if not info_file.is_file():
        raise ValueError(f"No saved dataset at {root}; record an episode first.")
    return json.loads(info_file.read_text(encoding="utf-8"))


def check_dataset(root):
    import pyarrow.parquet as pq

    info = saved_info(root)
    files = sorted((root / "data").rglob("*.parquet"))
    episodes = sorted((root / "meta/episodes").rglob("*.parquet"))
    rows = sum(pq.read_metadata(p).num_rows for p in files)
    episode_rows = sum(pq.read_metadata(p).num_rows for p in episodes)
    if info["total_episodes"] < 1 or rows < 1:
        raise ValueError("No completed episode data; metadata alone is not sufficient.")
    if rows != info["total_frames"] or episode_rows != info["total_episodes"]:
        raise ValueError("Frame/episode counts differ from metadata; review interrupted saves.")
    for key, feature in info["features"].items():
        if feature["dtype"] == "video":
            videos = list((root / "videos" / key).rglob("*.mp4"))
            if not videos or any(p.stat().st_size == 0 for p in videos):
                raise ValueError(f"Missing/empty camera videos for {key}.")
    print(f"Saved: {info['total_episodes']} episodes, {rows} frames at {info['fps']} FPS.")
    print("File/count check passed. Use view to check images, timing, and actual button activation.")


def merge_continuous_sessions(sessions, name):
    if len(sessions) != len(set(sessions)):
        raise ValueError("Specify each source session only once.")
    roots = [CONTINUOUS_ROOT / session for session in sessions]
    for root in roots:
        print(f"Checking source: {root}", flush=True)
        check_dataset(root)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = CONTINUOUS_MERGED_ROOT / name / stamp
    if not destination.resolve().is_relative_to(PROJECT):
        raise ValueError(f"Merge destination is outside the project: {destination}")
    repo_id = f"local/button_press_{name}_continuous_merged_{stamp}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Merging {', '.join(sessions)} into {destination}", flush=True)
    with TemporaryDirectory(prefix=".merge-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "dataset"
        code = run_module("lerobot.scripts.lerobot_edit_dataset", [
            f"--new_repo_id={repo_id}", f"--new_root={staged}",
            "--operation.type=merge",
            "--operation.repo_ids=" + json.dumps([f"local/button_press_{session}" for session in sessions]),
            "--operation.roots=" + json.dumps([str(root) for root in roots]),
        ])
        if code:
            return code
        check_dataset(staged)
        staged.rename(destination)
    print(f"Training dataset: {destination}")
    print(f"Dataset ID: {repo_id}")
    return 0


def preview_cameras(setup, seconds):
    # Only cameras are opened here. No serial connection or motor commands.
    import cv2
    import rerun as rr
    import rerun.blueprint as rrb
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    rr.init("button_press_camera_check")
    rr.spawn(memory_limit="10%")
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(*[
        rrb.Spatial2DView(origin=f"cameras/{name}", name=name)
        for name in setup["cameras"]
    ])))
    cameras = []
    output = PROJECT / "outputs/camera_samples/button_press"
    output.mkdir(parents=True, exist_ok=True)
    try:
        for name, camera_config in setup["cameras"].items():
            options = {k: v for k, v in camera_config.items() if k != "type"}
            camera = OpenCVCamera(OpenCVCameraConfig(**options))
            cameras.append((name, camera))
            camera.connect()
        start = time.monotonic()
        frame = 0
        while time.monotonic() - start < seconds:
            tick = time.monotonic()
            rr.set_time("frame", sequence=frame)
            for name, camera in cameras:
                image = camera.async_read()
                rr.log(f"cameras/{name}", rr.Image(image).compress(jpeg_quality=90))
                if frame == 0:
                    cv2.imwrite(str(output / f"{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            frame += 1
            time.sleep(max(0, 1 / setup["fps"] - (time.monotonic() - tick)))
        print(f"Previewed {frame} frames; snapshots: {output}")
    finally:
        for _, camera in cameras:
            if camera.is_connected:
                camera.disconnect()
        rr.rerun_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "cameras", "record", "view", "check", "merge"])
    parser.add_argument("--target", choices=TASKS, default="either")
    parser.add_argument("--session", help="Dataset or merge output name; default: <target>_v1")
    parser.add_argument("--sessions", nargs="+", help="For merge: source sessions in order; default: --session")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes to ADD in this run")
    parser.add_argument("--resume", action="store_true", help="Append to the same session")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to view")
    parser.add_argument("--slot", type=int, help="For check: numbered slot in --session")
    parser.add_argument("--seconds", type=float, default=15, help="Camera preview duration")
    args = parser.parse_args()
    os.environ.update(local_environment())
    session = args.session or f"{args.target}_v1"
    reserved = {"con", "prn", "aux", "nul", *[f"com{i}" for i in range(10)], *[f"lpt{i}" for i in range(10)]}
    for name in [session, *(args.sessions or [])]:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            parser.error("Use only lowercase letters, digits, underscores, and hyphens for session names.")
        if name in reserved:
            parser.error(f"Session name {name} is reserved on Windows.")
    if args.sessions and args.action != "merge":
        parser.error("--sessions is available only with merge")
    if args.episodes < 1 or args.seconds <= 0 or args.episode < 0 or (args.slot is not None and args.slot < 0):
        parser.error("Episodes/seconds must be positive; episode index must be nonnegative.")
    if args.slot is not None and args.action != "check":
        parser.error("--slot is available only with check")
    if args.action == "merge":
        return merge_continuous_sessions(args.sessions or [session], session)
    setup = load_setup()
    if not setup["cameras"]:
        raise ValueError("Configure at least one camera in setup.json for visual training.")
    root = CONTINUOUS_ROOT / session
    repo_id = f"local/button_press_{session}"
    manifest_path = HERE / "sessions" / f"{session}.json"
    task = TASKS[args.target]

    if args.action == "cameras":
        preview_cameras(setup, args.seconds)
        return 0
    if args.action == "check":
        if args.slot is not None:
            root = PROJECT / "recordings/button_press_individual" / session / f"episode-{args.slot:04d}"
        print(f"Checking: {root}")
        check_dataset(root)
        return 0
    if args.action == "view":
        info = saved_info(root)
        if args.episode >= info["total_episodes"]:
            raise ValueError(f"Episode {args.episode} is not saved in this dataset.")
        output_dir = PROJECT / "outputs/episode_reviews"
        output_dir.mkdir(parents=True, exist_ok=True)
        code = run_module("lerobot.scripts.lerobot_dataset_viz", [
            "--repo-id", repo_id, "--root", str(root),
            "--episode-index", str(args.episode), "--num-workers", "0",
            "--save", "1", "--output-dir", str(output_dir),
            "--display-compressed-images",
        ])
        if code:
            return code
        recording = output_dir / f"{repo_id.replace('/', '_')}_episode_{args.episode}.rrd"
        if not recording.is_file() or recording.stat().st_size == 0:
            raise ValueError(f"Rerun recording was not created: {recording}")
        viewer = Path(sys.executable).parent / "rerun.exe"
        if not viewer.is_file():
            raise FileNotFoundError(f"Rerun viewer executable is missing: {viewer}")
        # Keep the CLI attached to the terminal while the viewer is open.
        # Detached/background launches can exit without a visible window on Windows.
        print(f"Opening Rerun with {recording}. Close the viewer to return to PowerShell.", flush=True)
        return subprocess.call(
            [str(viewer), "--new", str(recording)],
            cwd=PROJECT,
            env=local_environment(),
        )

    signature = {"repo_id": repo_id, "task": task, "setup": setup}
    if args.resume:
        saved_info(root)
        if not manifest_path.is_file():
            raise ValueError("Missing session manifest; use a new session for this workflow.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["configuration"] != signature:
            raise ValueError("Task/setup changed. Restore the original settings or use a new session.")
    else:
        if root.exists() or manifest_path.exists():
            raise ValueError("Session already exists. Use --resume or choose a new --session.")
        manifest = {"configuration": signature, "runs": []}

    arguments = recording_arguments(setup, root, repo_id, task, args.episodes, args.resume)
    print(f"Task: {task}\nDataset: {root}", flush=True)
    if setup.get("button_distance_cm") is not None:
        print(f"Distance: {setup['button_distance_cm']} cm", flush=True)
    print(
        f"Add {args.episodes} episodes; {setup['episode_time_s']}s each; "
        f"{setup['reset_time_s']}s reset between episodes only.",
        flush=True,
    )
    if args.action == "plan":
        print("Preview only. No robot/camera connection; no dataset created.")
        print(json.dumps({"module": "lerobot.scripts.lerobot_record", "arguments": arguments}, indent=2))
        return 0

    from serial.tools import list_ports
    ports = {p.device.upper() for p in list_ports.comports()}
    for arm in (setup["follower"], setup["leader"]):
        if arm["port"].upper() not in ports:
            raise ValueError(f"{arm['port']} is not present. Check cables and setup.json.")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    run = {
        "started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "requested_additional_episodes": args.episodes,
        "resume": args.resume,
        "status": "started",
    }
    manifest["runs"].append(run)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        "Place both arms at the starting pose now. Recording starts immediately after "
        "LeRobot prints/says 'Recording episode 0'. Move the leader; watch the follower.",
        flush=True,
    )
    code = run_module("lerobot.scripts.lerobot_record", arguments)
    run.update(status="process_exited", exit_code=code)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if code == 0:
        check_dataset(root)
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
