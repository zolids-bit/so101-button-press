"""Measure saved ACT checkpoints without training or connecting to hardware.

The output is a retrospective inference-mode L1 curve, not a recovery of the
original stochastic training losses. Fixed frames are sampled within each
episode; the original last-ceil-fraction-per-task episode split is preserved.
"""

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

from collect import PROJECT, local_environment


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="ACT run directory under outputs/models/")
    parser.add_argument("--output-dir", type=Path, required=True, help="Evaluation report directory under outputs/reports/")
    parser.add_argument("--frames-per-episode", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.frames_per_episode < 1 or args.batch_size < 1:
        parser.error("Frame count and batch size must be positive")
    run = args.run if args.run.is_absolute() else PROJECT / args.run
    output = args.output_dir if args.output_dir.is_absolute() else PROJECT / args.output_dir
    if output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory to preserve existing measurements")
    checkpoints = sorted(
        path for path in (run / "checkpoints").glob("[0-9]*")
        if path.is_dir() and path.name.isdigit()
        and (path / "pretrained_model/model.safetensors").is_file()
    )
    if args.checkpoint_steps:
        requested = set(args.checkpoint_steps)
        checkpoints = [path for path in checkpoints if int(path.name) in requested]
        if {int(path.name) for path in checkpoints} != requested:
            parser.error("One or more requested checkpoints are unavailable")
    if not checkpoints:
        parser.error("No numbered ACT checkpoints found")

    os.environ.update(local_environment())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TORCH_HOME"] = str(PROJECT / ".cache/torch")
    os.environ["LEROBOT_VIDEO_DECODER_CACHE_SIZE"] = "2"
    import numpy as np
    import torch
    from safetensors.torch import load_model
    from torch.utils.data import DataLoader, Subset
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from train_act import install_pyav_serial_decoder

    torch.set_num_threads(2)
    torch.manual_seed(1000)
    install_pyav_serial_decoder()
    first_model = checkpoints[0] / "pretrained_model"
    cfg = TrainPipelineConfig.from_pretrained(first_model, local_files_only=True)
    if cfg.policy.type != "act" or cfg.dataset.streaming or cfg.dataset.image_transforms.enable:
        parser.error("This evaluator requires ACT and a non-augmented, non-streaming dataset")
    dataset_root = Path(cfg.dataset.root)
    if not dataset_root.is_absolute():
        dataset_root = PROJECT / dataset_root
    # Fail locally, rather than allowing a missing dataset to trigger a Hub lookup.
    with (dataset_root / "meta/info.json").open(encoding="utf-8") as stream:
        dataset_info = json.load(stream)
    cfg.dataset.root = dataset_root
    cfg.policy.device = args.device
    cfg.policy.pretrained_backbone_weights = None
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.tf32)

    dataset = make_dataset(cfg)
    episode_ids = dataset.episodes if dataset.episodes is not None else list(range(dataset.num_episodes))
    if cfg.dataset.episodes is not None or cfg.dataset.exclude_episodes:
        parser.error("Explicit episode filters are not supported by this evaluator")
    task_episodes = {}
    for episode_id in episode_ids:
        episode = dataset.meta.episodes[episode_id]
        task = episode["tasks"][0] if episode["tasks"] else ""
        task_episodes.setdefault(task, []).append(episode_id)
    split_episodes = {"train": [], "validation": []}
    for episodes in task_episodes.values():
        held_out = math.ceil(len(episodes) * cfg.dataset.eval_split)
        if held_out < 1 or held_out == len(episodes):
            parser.error("The saved evaluation fraction must leave both train and validation episodes")
        split_episodes["train"].extend(episodes[:-held_out])
        split_episodes["validation"].extend(episodes[-held_out:])
    if set(split_episodes["train"]) & set(split_episodes["validation"]):
        raise ValueError("Train and validation episodes overlap")

    sample_indices = {}
    for split, episodes in split_episodes.items():
        indices = []
        for episode_id in episodes:
            episode = dataset.meta.episodes[episode_id]
            start, end = int(episode["dataset_from_index"]), int(episode["dataset_to_index"])
            count = min(args.frames_per_episode, end - start)
            indices.extend(np.linspace(start, end - 1, count, dtype=np.int64).tolist())
        sample_indices[split] = indices

    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run": str(run.resolve()),
        "dataset_root": str(dataset_root.resolve()),
        "dataset_repo_id": cfg.dataset.repo_id,
        "dataset_info_sha256": digest(dataset_root / "meta/info.json"),
        "dataset_episodes": dataset_info["total_episodes"],
        "dataset_frames": dataset_info["total_frames"],
        "kind": "retrospective_checkpoint_evaluation",
        "original_training_history_recovered": False,
        "weight_updates": 0,
        "metric": "normalized_action_L1_valid_element_weighted",
        "metric_definition": "Sum of absolute normalized action errors divided by the number of valid, non-padded action elements across fixed samples.",
        "inference_mode": True,
        "latent": "zero (ACT evaluation mode)",
        "dropout": "disabled",
        "mixed_precision": "bf16" if args.device == "cuda" and cfg.accelerator.mixed_precision == "bf16" else "float32",
        "sampling": "Equally spaced inclusive frame indices within every original episode; same samples at every checkpoint.",
        "frames_per_episode": args.frames_per_episode,
        "batch_size": args.batch_size,
        "episode_split": split_episodes,
        "sample_indices": sample_indices,
        "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "checkpoints": [],
        "limitations": [
            "Both curves use deterministic evaluation-mode action L1; neither is the original minibatch L1-plus-KL training history.",
            "Samples are a fixed subset of frames, not exhaustive evaluation of every frame.",
            "Offline action error is not physical task success or Cartesian positioning accuracy.",
            "Saved normalization is reused unchanged; its original dataset statistics are not re-estimated.",
        ],
    }
    (output / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    fields = ["checkpoint_step", "split", "samples", "valid_action_elements", "normalized_action_l1"]
    initial_config = json.loads((first_model / "config.json").read_text(encoding="utf-8"))
    policy = None
    started = time.monotonic()
    with (output / "checkpoint_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        stream.flush()
        for checkpoint in checkpoints:
            model_dir = checkpoint / "pretrained_model"
            if json.loads((model_dir / "config.json").read_text(encoding="utf-8")) != initial_config:
                raise ValueError(f"Policy configuration changed at {checkpoint.name}")
            step = json.loads((checkpoint / "training_state/training_step.json").read_text())["step"]
            if step != int(checkpoint.name):
                raise ValueError(f"Inconsistent checkpoint step at {checkpoint}")
            if policy is None:
                policy = ACTPolicy.from_pretrained(model_dir, config=cfg.policy, local_files_only=True, strict=True)
            else:
                load_model(policy, str(model_dir / "model.safetensors"), strict=True, device=args.device)
            policy.eval()
            preprocessor, postprocessor = make_pre_post_processors(
                cfg.policy, pretrained_path=model_dir,
                preprocessor_overrides={"device_processor": {"device": args.device}},
            )
            del postprocessor
            for split, indices in sample_indices.items():
                loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=0, shuffle=False)
                numerator, denominator, samples = 0.0, 0, 0
                with torch.inference_mode():
                    for batch in loader:
                        for camera_key in dataset.meta.camera_keys:
                            if batch[camera_key].dtype == torch.uint8:
                                batch[camera_key] = batch[camera_key].float() / 255.0
                        processed = preprocessor(batch)
                        context = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=manifest["mixed_precision"] == "bf16") if args.device == "cuda" else nullcontext()
                        with context:
                            loss, losses = policy(processed)
                        if not torch.isfinite(loss):
                            raise ValueError(f"Non-finite loss at {checkpoint.name}/{split}")
                        if not math.isclose(loss.item(), losses["l1_loss"], rel_tol=1e-6, abs_tol=1e-7):
                            raise ValueError("Evaluation loss unexpectedly includes a non-L1 term")
                        valid = int((~processed["action_is_pad"]).sum().item()) * processed["action"].shape[-1]
                        numerator += losses["l1_loss"] * valid
                        denominator += valid
                        samples += processed["action"].shape[0]
                        del batch, processed, loss
                if samples != len(indices) or denominator < 1:
                    raise ValueError("Evaluation did not cover the expected valid samples")
                writer.writerow({"checkpoint_step": step, "split": split, "samples": samples, "valid_action_elements": denominator, "normalized_action_l1": numerator / denominator})
                stream.flush()
                print(f"Checkpoint {step}: {split}, {samples} fixed samples evaluated; elapsed {time.monotonic() - started:.0f}s", flush=True)
                gc.collect()
            manifest["checkpoints"].append({"step": step, "model_sha256": digest(model_dir / "model.safetensors"), "normalizer_sha256": digest(model_dir / "policy_preprocessor_step_3_normalizer_processor.safetensors")})
            (output / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["completed"] = True
    manifest["elapsed_seconds"] = time.monotonic() - started
    (output / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved checkpoint evaluation to {output}", flush=True)


if __name__ == "__main__":
    main()
