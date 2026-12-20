"""Recompute ACT loss components at saved checkpoints without weight updates.

Each checkpoint is evaluated on the same fixed episode samples. Submodules stay in
evaluation mode, while the ACT model's VAE path is enabled. Zero reparameterization
noise makes the reconstruction use the posterior mean. These curves are retrospective
diagnostics, not the original minibatch training history.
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
from unittest.mock import patch

from collect import PROJECT, local_environment


FIELDS = (
    "checkpoint_step", "split", "episodes", "samples", "valid_action_elements",
    "reconstruction_l1", "kl_divergence", "weighted_kl", "total_objective",
)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames-per-episode", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.frames_per_episode < 1 or args.batch_size < 1:
        parser.error("Frame count and batch size must be positive")

    run = args.run if args.run.is_absolute() else PROJECT / args.run
    output = args.output_dir if args.output_dir.is_absolute() else PROJECT / args.output_dir
    checkpoints = sorted(
        p for p in (run / "checkpoints").glob("[0-9]*")
        if p.is_dir() and p.name.isdigit()
        and (p / "pretrained_model/model.safetensors").is_file()
        and (p / "training_state/training_step.json").is_file()
    )
    if not checkpoints:
        parser.error("No complete numbered checkpoints found")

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
    install_pyav_serial_decoder()
    first_model = checkpoints[0] / "pretrained_model"
    cfg = TrainPipelineConfig.from_pretrained(first_model, local_files_only=True)
    if cfg.policy.type != "act" or not cfg.policy.use_vae:
        parser.error("This evaluator requires an ACT policy with its VAE enabled")
    if cfg.dataset.streaming or cfg.dataset.image_transforms.enable:
        parser.error("This evaluator requires a non-augmented, non-streaming dataset")
    if cfg.dataset.episodes is not None or cfg.dataset.exclude_episodes:
        parser.error("Explicit episode filters are not supported")
    dataset_root = Path(cfg.dataset.root)
    if not dataset_root.is_absolute():
        dataset_root = PROJECT / dataset_root
    with (dataset_root / "meta/info.json").open(encoding="utf-8") as stream:
        info = json.load(stream)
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
    task_episodes = {}
    for episode_id in episode_ids:
        episode = dataset.meta.episodes[episode_id]
        task = episode["tasks"][0] if episode["tasks"] else ""
        task_episodes.setdefault(task, []).append(episode_id)
    split_episodes = {"train": [], "validation": []}
    for episodes in task_episodes.values():
        held_out = math.ceil(len(episodes) * cfg.dataset.eval_split)
        if not 0 < held_out < len(episodes):
            parser.error("Saved split must leave training and validation episodes")
        split_episodes["train"].extend(episodes[:-held_out])
        split_episodes["validation"].extend(episodes[-held_out:])
    if set(split_episodes["train"]) & set(split_episodes["validation"]):
        raise ValueError("Train and validation episodes overlap")

    sample_indices = {}
    for split, episodes in split_episodes.items():
        indices = []
        for episode_id in episodes:
            episode = dataset.meta.episodes[episode_id]
            start = int(episode["dataset_from_index"])
            end = int(episode["dataset_to_index"])
            count = min(args.frames_per_episode, end - start)
            indices.extend(np.linspace(start, end - 1, count, dtype=np.int64).tolist())
        sample_indices[split] = indices

    steps = [int(p.name) for p in checkpoints]
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "retrospective_ACT_posterior_mean_loss_components",
        "run": str(run.resolve()),
        "dataset_root": str(dataset_root.resolve()),
        "dataset_repo_id": cfg.dataset.repo_id,
        "dataset_info_sha256": file_hash(dataset_root / "meta/info.json"),
        "dataset_episodes": info["total_episodes"],
        "dataset_frames": info["total_frames"],
        "checkpoint_steps": steps,
        "episode_split": split_episodes,
        "sample_indices": sample_indices,
        "frames_per_episode": args.frames_per_episode,
        "batch_size": args.batch_size,
        "kl_weight": cfg.policy.kl_weight,
        "latent": "posterior mean; reparameterization noise fixed to zero",
        "submodules": "evaluation mode: dropout disabled and saved batch-normalization statistics retained",
        "metric_definition": {
            "reconstruction_l1": "Absolute normalized action error, pooled over valid non-padded elements",
            "kl_divergence": "Analytic diagonal-Gaussian KL to N(0,I), summed across latent dimensions and averaged over sampled frames",
            "weighted_kl": "kl_weight times kl_divergence",
            "total_objective": "reconstruction_l1 plus weighted_kl",
        },
        "weight_updates": 0,
        "original_training_history_recovered": False,
        "device": args.device,
        "mixed_precision": "bf16" if args.device == "cuda" and cfg.accelerator.mixed_precision == "bf16" else "float32",
        "completed_steps": [],
        "completed": False,
    }
    metrics_path = output / "checkpoint_loss_components.csv"
    manifest_path = output / "provenance.json"
    if output.exists() and any(output.iterdir()):
        if not metrics_path.is_file() or not manifest_path.is_file():
            parser.error("Output directory contains unrelated files")
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("kind", "run", "dataset_info_sha256", "checkpoint_steps", "episode_split", "sample_indices", "frames_per_episode", "batch_size", "kl_weight", "device", "mixed_precision"):
            if old.get(key) != manifest[key]:
                parser.error(f"Cannot resume with changed {key}")
        with metrics_path.open(newline="", encoding="utf-8") as stream:
            old_rows = list(csv.DictReader(stream))
        completed_steps = old.get("completed_steps", [])
        expected = [(str(step), split) for step in completed_steps for split in ("train", "validation")]
        actual = [(row["checkpoint_step"], row["split"]) for row in old_rows]
        if actual != expected:
            parser.error("Existing CSV does not match completed checkpoint records")
        manifest = old
    else:
        output.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=FIELDS).writeheader()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    initial_config = json.loads((first_model / "config.json").read_text(encoding="utf-8"))
    policy = None
    remaining = [p for p in checkpoints if int(p.name) not in manifest["completed_steps"]]
    if not remaining:
        print(f"All {len(steps)} checkpoints already evaluated in {output}", flush=True)
        return

    with metrics_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        for checkpoint in remaining:
            step = int(checkpoint.name)
            model_dir = checkpoint / "pretrained_model"
            if json.loads((model_dir / "config.json").read_text(encoding="utf-8")) != initial_config:
                raise ValueError(f"Policy configuration changed at {checkpoint.name}")
            saved_step = json.loads((checkpoint / "training_state/training_step.json").read_text(encoding="utf-8"))["step"]
            if saved_step != step:
                raise ValueError(f"Checkpoint step mismatch at {checkpoint}")
            if policy is None:
                policy = ACTPolicy.from_pretrained(model_dir, config=cfg.policy, local_files_only=True, strict=True)
            else:
                load_model(policy, str(model_dir / "model.safetensors"), strict=True, device=args.device)
            policy.eval()
            # Only this root flag enables the variational encoder. All child modules
            # retain evaluation behavior, including dropout and batch normalization.
            policy.model.training = True
            preprocessor, postprocessor = make_pre_post_processors(
                cfg.policy, pretrained_path=model_dir,
                preprocessor_overrides={"device_processor": {"device": args.device}},
            )
            del postprocessor
            step_rows = []
            for split, indices in sample_indices.items():
                loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=0, shuffle=False)
                l1_sum = kl_sum = 0.0
                valid_elements = samples = 0
                with torch.inference_mode():
                    for batch in loader:
                        for camera_key in dataset.meta.camera_keys:
                            if batch[camera_key].dtype == torch.uint8:
                                batch[camera_key] = batch[camera_key].float() / 255.0
                        processed = preprocessor(batch)
                        context = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=manifest["mixed_precision"] == "bf16") if args.device == "cuda" else nullcontext()
                        with context, patch.object(torch, "randn_like", lambda tensor: torch.zeros_like(tensor)):
                            loss, components = policy(processed)
                        if "kld_loss" not in components or not torch.isfinite(loss):
                            raise ValueError(f"Missing or invalid KL at {step}/{split}")
                        if not math.isclose(loss.item(), components["l1_loss"] + cfg.policy.kl_weight * components["kld_loss"], rel_tol=1e-3, abs_tol=1e-4):
                            raise ValueError(f"Loss decomposition mismatch at {step}/{split}")
                        count = int((~processed["action_is_pad"]).sum().item()) * processed["action"].shape[-1]
                        batch_size = processed["action"].shape[0]
                        l1_sum += components["l1_loss"] * count
                        kl_sum += components["kld_loss"] * batch_size
                        valid_elements += count
                        samples += batch_size
                if samples != len(indices) or valid_elements < 1:
                    raise ValueError(f"Incomplete sample coverage at {step}/{split}")
                l1 = l1_sum / valid_elements
                kl = kl_sum / samples
                row = {
                    "checkpoint_step": step, "split": split, "episodes": len(split_episodes[split]),
                    "samples": samples, "valid_action_elements": valid_elements,
                    "reconstruction_l1": l1, "kl_divergence": kl,
                    "weighted_kl": cfg.policy.kl_weight * kl,
                    "total_objective": l1 + cfg.policy.kl_weight * kl,
                }
                step_rows.append(row)
                print(f"{run.name} step {step}: {split} {samples} frames; L1={l1:.5f}, KL={kl:.5f}, total={row['total_objective']:.5f}", flush=True)
            policy.model.training = False
            for row in step_rows:
                writer.writerow(row)
            stream.flush()
            manifest["completed_steps"].append(step)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            gc.collect()

    manifest["completed"] = len(manifest["completed_steps"]) == len(steps)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(manifest['completed_steps'])} checkpoint evaluations to {output}", flush=True)


if __name__ == "__main__":
    main()
