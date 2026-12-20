"""Run LeRobot training with epoch budgeting and Windows checkpoint support."""

import argparse
import logging
import math
import os
from pathlib import Path
import sys

from collect import PROJECT, local_environment


def install_epoch_budget(lerobot_train, epochs: float) -> None:
    from accelerate.state import PartialState
    from lerobot.datasets.sampler import EpisodeAwareSampler

    original_make_datasets = lerobot_train.make_train_eval_datasets

    def make_datasets_with_epoch_budget(cfg):
        if cfg.dataset.streaming:
            raise ValueError("Use --steps for streaming data, whose epoch length is unknown.")
        dataset, evaluation = original_make_datasets(cfg)
        policy_config = cfg.trainable_config
        sampler = EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=dataset.episodes,
            drop_n_first_frames=getattr(policy_config, "drop_n_first_frames", 0),
            drop_n_last_frames=getattr(policy_config, "drop_n_last_frames", 0),
            absolute_to_relative_idx=dataset.absolute_to_relative_idx,
        )
        state = PartialState()
        topology = lerobot_train.ParallelDims.from_config(
            cfg.parallelism, state.num_processes, state.device.type
        )
        steps_per_epoch = math.ceil(len(sampler) / (cfg.batch_size * topology.dp_world_size))
        cfg.steps = math.ceil(epochs * steps_per_epoch)
        logging.info(
            "Training budget: %g epochs, %d training frames, %d steps per epoch, %d total steps.",
            epochs, len(sampler), steps_per_epoch, cfg.steps,
        )
        return dataset, evaluation

    lerobot_train.make_train_eval_datasets = make_datasets_with_epoch_budget


def install_pyav_serial_decoder() -> None:
    from lerobot.datasets.dataset_reader import DatasetReader
    from lerobot.datasets.utils import shift_timestamps
    from lerobot.datasets.video_utils import decode_video_frames, dequantize_depth_frames
    original_query_videos = DatasetReader._query_videos

    def query_videos_without_pyav_threads(
        reader: DatasetReader, query_timestamps: dict[str, list[float]], ep_idx: int
    ) -> dict:
        # LeRobot 0.7.0 creates a new thread pool for each two-camera sample.
        # On this Windows/PyAV setup, those short-lived pools retain host RAM.
        # Decode each camera in order; preserve LeRobot's timestamp and depth logic.
        if reader._video_backend != "pyav" or len(query_timestamps) <= 1:
            return original_query_videos(reader, query_timestamps, ep_idx)
        episode = reader._meta.episodes[ep_idx]
        result = {}
        for video_key, timestamps in query_timestamps.items():
            shifted = shift_timestamps(timestamps, episode[f"videos/{video_key}/from_timestamp"])
            video_path = reader.root / reader._meta.get_video_file_path(ep_idx, video_key)
            frames = decode_video_frames(
                video_path,
                shifted,
                reader._tolerance_s,
                reader._video_backend,
                return_uint8=reader._return_uint8,
                is_depth=video_key in reader._meta.depth_keys,
            )
            if video_key in reader._meta.depth_keys:
                frames = dequantize_depth_frames(
                    frames, reader._depth_encoder_configs[video_key], reader._depth_output_unit
                )
            result[video_key] = frames.squeeze(0)
        return result

    DatasetReader._query_videos = query_videos_without_pyav_threads


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--epochs", type=float)
    options, training_arguments = parser.parse_known_args()
    explicit_steps = any(argument == "--steps" or argument.startswith("--steps=") for argument in training_arguments)
    saved_configuration = any(
        argument == "--config_path" or argument.startswith("--config_path=")
        for argument in training_arguments
    )
    if options.epochs is not None and (not math.isfinite(options.epochs) or options.epochs <= 0):
        parser.error("--epochs must be a finite positive number")
    if options.epochs is not None and explicit_steps:
        parser.error("Specify either --epochs or --steps")
    epochs = options.epochs
    if epochs is None and not explicit_steps and not saved_configuration:
        epochs = 9.0
    sys.argv[1:] = training_arguments
    if "--help" in training_arguments or "-h" in training_arguments:
        print("Project option --epochs N sets the training passes after the validation split. Fresh local runs default to 9 epochs. --steps overrides this default.", flush=True)

    os.environ.update(local_environment())
    for variable, relative in (
        ("HF_DATASETS_CACHE", ".cache/huggingface/datasets"),
        ("TORCH_HOME", ".cache/torch"),
    ):
        cache = PROJECT / relative
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)

    install_pyav_serial_decoder()
    from lerobot.scripts import lerobot_train

    if options.epochs is not None and lerobot_train._remote_target_in_argv():
        parser.error("The local --epochs option requires a local run; use --steps for remote jobs")
    if epochs is not None and not lerobot_train._remote_target_in_argv():
        install_epoch_budget(lerobot_train, epochs)

    original_update_last = lerobot_train.update_last_checkpoint

    def update_last_checkpoint(checkpoint_dir: Path) -> None:
        try:
            original_update_last(checkpoint_dir)
        except OSError as exc:
            if sys.platform != "win32" or getattr(exc, "winerror", None) != 1314:
                raise
            logging.warning(
                "Windows cannot create the 'last' symlink; saved the numbered checkpoint.",
            )
        marker = checkpoint_dir.parent / "last_checkpoint.txt"
        marker.write_text(checkpoint_dir.name + "\n", encoding="utf-8")

    lerobot_train.update_last_checkpoint = update_last_checkpoint
    lerobot_train.main()


if __name__ == "__main__":
    main()
