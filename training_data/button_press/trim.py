"""Create a motion-trimmed LeRobot training copy, preserving source recordings."""

import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import mkdtemp

from collect import PROJECT, check_dataset, local_environment
from train import MERGED_ROOTS, newest_merge


META_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


@contextmanager
def staging_directory(parent):
    directory = Path(mkdtemp(prefix=".trim-", dir=parent))
    try:
        yield directory
    except BaseException:
        print(f"Incomplete copy retained for inspection: {directory}", flush=True)
        raise
    else:
        directory.rmdir()


def read_tables(directory):
    import pyarrow as pa
    import pyarrow.parquet as pq

    return pa.concat_tables([pq.read_table(p) for p in sorted(directory.rglob("*.parquet"))])


def motion_window(episode, features, fps, arm_tolerance, gripper_tolerance, pre_roll, settling):
    """Keep all deviations from the initial/final pose, plus context at either end."""
    import numpy as np

    starts, stops = [], []
    reference_frames = max(1, round(0.5 * fps))
    for key in ("observation.state", "action"):
        values = np.stack(episode[key].to_pylist())
        names = features[key]["names"]
        if len(names) != values.shape[1]:
            raise ValueError(f"Missing joint names for {key}")
        thresholds = np.array([
            gripper_tolerance if name.startswith("gripper") else arm_tolerance for name in names
        ])
        start_pose = np.median(values[:reference_frames], axis=0)
        final_pose = np.median(values[-reference_frames:], axis=0)
        start_away = np.flatnonzero(np.any(np.abs(values - start_pose) > thresholds, axis=1))
        end_away = np.flatnonzero(np.any(np.abs(values - final_pose) > thresholds, axis=1))
        if not len(start_away) or not len(end_away):
            raise ValueError("No clear motion detected; review this episode before trimming")
        starts.append(int(start_away[0]))
        stops.append(int(end_away[-1]) + 1)
    start = max(0, min(starts) - math.ceil(pre_roll * fps))
    stop = min(len(episode), max(stops) + math.ceil(settling * fps))
    if stop <= start:
        raise ValueError("Motion window is empty")
    return start, stop


class VideoCursor:
    """Read selected frames in increasing order without seeking or buffering a video."""

    def __init__(self, fps):
        self.fps = fps
        self.path = None
        self.container = None
        self.next_index = 0

    def close(self):
        if self.container is not None:
            self.container.close()
            self.container = None

    def read(self, path, index):
        import av

        if path != self.path:
            self.close()
            self.container = av.open(str(path))
            stream = self.container.streams.video[0]
            stream.thread_count = 2
            self.frames = iter(self.container.decode(stream))
            self.path, self.next_index = path, 0
        if index < self.next_index:
            raise ValueError(f"Video ranges overlap or run backwards: {path}, frame {index}")
        while self.next_index <= index:
            frame = next(self.frames)
            self.next_index += 1
        if frame.time is None or abs(frame.time - index / self.fps) > 1e-3:
            raise ValueError(f"Video timestamp mismatch at {path}, frame {index}")
        return frame.to_ndarray(format="rgb24")


def validate_copy(root):
    """Check exact source slices, normalization stats, and ACT-ready camera/action samples."""
    import av
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from train_act import install_pyav_serial_decoder

    install_pyav_serial_decoder()
    provenance = json.loads((root / "trim_provenance.json").read_text(encoding="utf-8"))
    source = PROJECT / provenance["source_root"]
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    source_info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    stats = json.loads((root / "meta/stats.json").read_text(encoding="utf-8"))
    data, original = read_tables(root / "data"), read_tables(source / "data")
    source_episodes = read_tables(source / "meta/episodes").to_pylist()
    episodes = read_tables(root / "meta/episodes").to_pylist()
    with (root / "trim_windows.csv").open(newline="", encoding="utf-8") as stream:
        windows = [{k: int(v) for k, v in row.items() if k != "retained_seconds"}
                   for row in csv.DictReader(stream)]
    video_keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    for key in video_keys:
        frame_count = 0
        for path in sorted((root / "videos" / key).rglob("*.mp4")):
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                if stream.frames <= 0 or float(stream.average_rate) != info["fps"]:
                    raise ValueError(f"Missing video frame count or incorrect FPS: {path}")
                frame_count += stream.frames
        if frame_count != len(data):
            raise ValueError(f"Video/data frame counts differ for {key}: {frame_count} versus {len(data)}")
    for key in ("action", "observation.state"):
        values = np.array(data[key].to_pylist(), dtype=np.float64)
        for statistic, expected in (("min", values.min(0)), ("max", values.max(0)),
                                    ("mean", values.mean(0)), ("std", values.std(0))):
            if not np.allclose(stats[key][statistic], expected, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Incorrect retained-frame statistics: {key}/{statistic}")
        if stats[key]["count"] != [len(data)]:
            raise ValueError(f"Incorrect retained-frame count for {key}")
    dataset = LeRobotDataset(provenance["repo_id"], root=root, video_backend="pyav",
                            return_uint8=True, delta_timestamps={"action": [i / info["fps"] for i in range(100)]})
    errors, samples = [], 0
    with ExitStack() as stack:
        cursors = {key: VideoCursor(info["fps"]) for key in video_keys}
        for cursor in cursors.values():
            stack.callback(cursor.close)
        for row, source_row, window in zip(episodes, source_episodes, windows, strict=True):
            length, offset = row["length"], row["dataset_from_index"]
            selected = data.slice(offset, length)
            expected = original.slice(source_row["dataset_from_index"] + window["source_start_frame"], length)
            for key in ("action", "observation.state"):
                if not np.array_equal(np.array(selected[key].to_pylist()), np.array(expected[key].to_pylist())):
                    raise ValueError(f"Retained {key} differs from source in episode {row['episode_index']}")
            if selected["frame_index"].to_pylist() != list(range(length)):
                raise ValueError("Frame indices are not contiguous")
            if not np.allclose(selected["timestamp"].to_numpy(), np.arange(length) / info["fps"], atol=1e-4):
                raise ValueError("Incorrect reset episode timestamps")
            for local_index in sorted({0, length // 2, length - 1}):
                sample = dataset[offset + local_index]
                indices = np.minimum(np.arange(local_index, local_index + 100), length - 1)
                if not np.array_equal(sample["action"].numpy(), np.array(selected["action"].to_pylist(), dtype=np.float32)[indices]):
                    raise ValueError("ACT action chunks do not match episode-local targets")
                for key in video_keys:
                    path = source / source_info["video_path"].format(
                        video_key=key, chunk_index=source_row[f"videos/{key}/chunk_index"],
                        file_index=source_row[f"videos/{key}/file_index"],
                    )
                    index = round(source_row[f"videos/{key}/from_timestamp"] * info["fps"]) + window["source_start_frame"] + local_index
                    image = cursors[key].read(path, index)
                    actual = sample[key].permute(1, 2, 0).numpy()
                    if actual.shape != image.shape or actual.dtype != np.uint8:
                        raise ValueError("Unexpected camera shape or dtype")
                    error = float(np.abs(actual.astype(float) - image).mean())
                    if error > 5:
                        raise ValueError(f"Camera/source mismatch: episode {row['episode_index']}, {key}: {error}")
                    errors.append(error)
                samples += 1
    report = {"episodes": len(episodes), "frames": len(data), "loaded_samples": samples,
              "camera_frames_compared": len(errors), "max_camera_rgb_mean_absolute_error_0_255": max(errors),
              "exact_retained_state_and_action_match": True, "normalization_stats_match_retained_frames": True,
              "act_100_frame_chunks_and_episode_padding_checked": True, "camera_frame_counts_match_data": True}
    (root / "trim_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--source", choices=tuple(MERGED_ROOTS), required=True)
    parser.add_argument("--output-session", help="Default: <session>_trimmed")
    parser.add_argument("--pre-roll-seconds", type=float, default=0.5)
    parser.add_argument("--settling-seconds", type=float, default=1.0)
    parser.add_argument("--arm-tolerance-degrees", type=float, default=2.0)
    parser.add_argument("--gripper-tolerance", type=float, default=1.0,
                        help="Gripper position units (0-100 in these recordings)")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    output_session = args.output_session or args.session + "_trimmed"
    for name in (args.session, output_session):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            parser.error("Session names use lowercase letters, digits, underscores, and hyphens")
    if output_session == args.session:
        parser.error("Choose a separate output session for the trimmed copy")
    for value in (args.pre_roll_seconds, args.settling_seconds):
        if not math.isfinite(value) or value < 0:
            parser.error("Context durations must be finite and nonnegative")
    for value in (args.arm_tolerance_degrees, args.gripper_tolerance):
        if not math.isfinite(value) or value <= 0:
            parser.error("Motion tolerances must be finite and positive")
    os.environ.update(local_environment())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import numpy as np
    import av

    av.logging.set_level(av.logging.ERROR)

    source, source_id = newest_merge(args.session, args.source)
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if info["robot_type"] != "so_follower":
        parser.error("This motion threshold is intended for SO follower joint recordings")
    fps = info["fps"]
    data = read_tables(source / "data")
    episodes = read_tables(source / "meta/episodes").to_pylist()
    episodes.sort(key=lambda row: row["episode_index"])
    windows = []
    for expected_index, row in enumerate(episodes):
        if row["episode_index"] != expected_index:
            raise ValueError("Source episodes must be contiguous and start at zero")
        episode = data.slice(row["dataset_from_index"], row["length"])
        if episode["episode_index"].to_pylist() != [expected_index] * len(episode):
            raise ValueError("Episode metadata does not match source data")
        if not np.allclose(episode["timestamp"].to_numpy(), np.arange(len(episode)) / fps, atol=1e-4):
            raise ValueError("Source timestamps are not regular at the dataset FPS")
        try:
            start, stop = motion_window(episode, info["features"], fps, args.arm_tolerance_degrees,
                                        args.gripper_tolerance, args.pre_roll_seconds, args.settling_seconds)
        except ValueError as error:
            raise ValueError(f"Episode {expected_index}: {error}") from error
        windows.append({"episode_index": expected_index, "source_frames": len(episode),
                        "source_start_frame": start, "source_stop_frame_exclusive": stop,
                        "retained_frames": stop - start, "removed_leading_frames": start,
                        "removed_trailing_frames": len(episode) - stop,
                        "retained_seconds": (stop - start) / fps})
    total = sum(w["retained_frames"] for w in windows)
    print(f"{args.session}: {len(windows)} episodes, {len(data):,} -> {total:,} frames "
          f"({100 * (1 - total / len(data)):.1f}% removed)", flush=True)
    for window in windows:
        print(f"  episode {window['episode_index']:02}: "
              f"[{window['source_start_frame']}:{window['source_stop_frame_exclusive']}] "
              f"{window['retained_seconds']:.2f}s", flush=True)
    if args.plan:
        return 0

    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = MERGED_ROOTS[args.source] / output_session / stamp
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = "merged" if args.source == "individual" else "continuous_merged"
    repo_id = f"local/button_press_{output_session}_{suffix}_{stamp}"
    features = {k: deepcopy(v) for k, v in info["features"].items() if k not in META_KEYS}
    video_keys = [k for k, v in features.items() if v["dtype"] == "video"]
    for key in video_keys:
        features[key].pop("info", None)  # The writer records the new encoder's actual settings.
    source_hashes = {}
    for path in [source / "meta/info.json", *sorted((source / "data").rglob("*.parquet"))]:
        with path.open("rb") as stream:
            source_hashes[path.relative_to(source).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()

    with staging_directory(destination.parent) as temp:
        stage = Path(temp) / "dataset"
        writer = LeRobotDataset.create(
            repo_id=repo_id, root=stage, fps=fps, features=features,
            robot_type=info["robot_type"], video_backend="pyav", streaming_encoding=True,
            # The real-time writer drops frames after a 0.1s queue timeout. An offline
            # conversion can feed faster than encoding; buffer one complete episode.
            encoder_queue_maxsize=max(w["retained_frames"] for w in windows) + 1,
            video_files_size_in_mb=1,
            encoder_threads=2, rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, preset="fast", g=2),
        )
        try:
            with ExitStack() as stack:
                cursors = {key: VideoCursor(fps) for key in video_keys}
                for cursor in cursors.values():
                    stack.callback(cursor.close)
                for row, window in zip(episodes, windows, strict=True):
                    start, stop = window["source_start_frame"], window["source_stop_frame_exclusive"]
                    episode = data.slice(row["dataset_from_index"], row["length"])
                    values = {key: np.asarray(episode[key].to_pylist(), dtype=feature["dtype"])
                              for key, feature in features.items() if key not in video_keys}
                    if len(row["tasks"]) != 1:
                        raise ValueError("Review multi-task episodes before trimming")
                    for frame_index in range(start, stop):
                        frame = {key: array[frame_index].copy() for key, array in values.items()}
                        frame["task"] = row["tasks"][0]
                        for key in video_keys:
                            offset = row[f"videos/{key}/from_timestamp"] * fps
                            if abs(offset - round(offset)) > 1e-3:
                                raise ValueError("Source video boundary is not aligned to a frame")
                            path = source / info["video_path"].format(
                                video_key=key, chunk_index=row[f"videos/{key}/chunk_index"],
                                file_index=row[f"videos/{key}/file_index"],
                            )
                            frame[key] = cursors[key].read(path, round(offset) + frame_index)
                        writer.add_frame(frame)
                    writer.save_episode(parallel_encoding=False)
                    print(f"Saved episode {window['episode_index'] + 1}/{len(windows)} "
                          f"({stop - start} frames)", flush=True)
        finally:
            writer.finalize()

        check_dataset(stage)
        trimmed_data = read_tables(stage / "data")
        offset = 0
        for row, window in zip(episodes, windows, strict=True):
            length = window["retained_frames"]
            original = data.slice(row["dataset_from_index"] + window["source_start_frame"], length)
            actual = trimmed_data.slice(offset, length)
            for key in features:
                if key not in video_keys and not np.array_equal(
                    np.array(original[key].to_pylist()), np.array(actual[key].to_pylist())
                ):
                    raise ValueError(f"Retained values changed: episode {row['episode_index']}, {key}")
            offset += length
        if len(trimmed_data) != total:
            raise ValueError("Trimmed frame count mismatch")
        with (stage / "trim_windows.csv").open("w", newline="", encoding="utf-8") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=list(windows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(windows)
        provenance = {
            "source_root": source.relative_to(PROJECT).as_posix(), "source_repo_id": source_id,
            "repo_id": repo_id, "source_file_sha256": source_hashes, "source_frames": len(data),
            "retained_frames": total, "episodes": len(windows), "settings": vars(args),
            "method": "Both state and action; initial/final median of 0.5s; deviations above joint "
                      "tolerances; half-open contiguous windows with pre-roll and settling context. "
                      "This detects motion, not successful electrical button activation.",
            "video_encoding": "Decoded RGB frames re-encoded as H.264, CRF 18, GOP 2, fast preset.",
            "statistics": "Recomputed by the LeRobot writer from retained numeric and RGB frames.",
            "validation": "All retained numeric values exactly match source slices; video/data "
                          "timestamps checked at every input frame; metadata frame counts checked.",
        }
        (stage / "trim_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        slot_map = source / "slot_map.json"
        if slot_map.is_file():
            (stage / "slot_map.json").write_bytes(slot_map.read_bytes())
        validate_copy(stage)
        stage.rename(destination)
    print(f"Ready: {destination}\nDataset ID: {repo_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
