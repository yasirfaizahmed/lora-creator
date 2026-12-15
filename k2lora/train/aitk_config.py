"""Build the ostris/ai-toolkit job config for a Krea 2 character LoRA.

Settings follow ai-toolkit's own Krea 2 (raw) preset: arch `krea2`, base
`krea/Krea-2-Raw`, flow-matching, linear timestep sampling, no conv LoRA.
Train on Raw, run on Turbo (Krea's recommendation).
"""

from __future__ import annotations

from typing import Any

import yaml

from ..config import PipelineConfig


def auto_steps(n_images: int) -> int:
    """~100 steps per image, rounded to 250 and clamped to 1250..3000."""
    steps = round(n_images * 100 / 250) * 250
    return int(min(3000, max(1250, steps)))


def resolve_steps(cfg: PipelineConfig, n_images: int) -> int:
    return auto_steps(n_images) if cfg.train.steps == "auto" else int(cfg.train.steps)


def build_aitk_config(
    cfg: PipelineConfig,
    *,
    name: str,
    n_images: int,
    trigger: str,
    sample_prompts: list[str],
    dataset_path: str,
    training_folder: str,
) -> dict[str, Any]:
    tc = cfg.train
    steps = resolve_steps(cfg, n_images)
    process: dict[str, Any] = {
        "type": "sd_trainer",
        "training_folder": training_folder,
        "device": "cuda:0",
        "network": {"type": "lora", "linear": tc.rank, "linear_alpha": tc.alpha},
        "save": {
            "dtype": "bf16",
            "save_every": tc.save_every,
            # keep every checkpoint so you can pick the best step after looking at samples
            "max_step_saves_to_keep": max(1, steps // tc.save_every + 1),
        },
        "datasets": [
            {
                "folder_path": dataset_path,
                "caption_ext": "txt",
                "caption_dropout_rate": tc.caption_dropout,
                "shuffle_tokens": False,
                "cache_latents_to_disk": True,
                "resolution": list(tc.resolutions),
            }
        ],
        "train": {
            "batch_size": tc.batch_size,
            "steps": steps,
            "gradient_accumulation": tc.gradient_accumulation,
            "train_unet": True,
            "train_text_encoder": False,
            "gradient_checkpointing": True,
            "noise_scheduler": "flowmatch",
            "timestep_type": tc.timestep_type,
            "optimizer": tc.optimizer,
            "lr": tc.lr,
            "dtype": "bf16",
            "cache_text_embeddings": tc.cache_text_embeddings,
        },
        "model": {
            "name_or_path": tc.base_model,
            "arch": "krea2",
            "quantize": tc.quantize,
            "quantize_te": tc.quantize,
            "low_vram": tc.quantize,
        },
        "sample": {
            "sampler": "flowmatch",
            "sample_every": tc.sample_every,
            "width": 1024,
            "height": 1024,
            # prompts already contain the literal trigger (works with or without cached text embeddings)
            "prompts": list(sample_prompts),
            "neg": "",
            "seed": tc.seed,
            "walk_seed": True,
            "guidance_scale": tc.sample_guidance,
            "sample_steps": tc.sample_steps,
        },
    }
    if not tc.cache_text_embeddings:
        # Captions already contain the trigger; this only adds it where missing.
        # ai-toolkit ignores trigger words when text embeddings are cached.
        process["trigger_word"] = trigger
    return {
        "job": "extension",
        "config": {"name": name, "process": [process]},
        "meta": {"name": "[name]", "version": "1.0", "trigger": trigger, "base_model": tc.base_model, "generator": "k2lora"},
    }


def dump_yaml(conf: dict) -> str:
    return yaml.safe_dump(conf, sort_keys=False, allow_unicode=True, width=1000)
