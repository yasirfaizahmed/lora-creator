"""Pipeline configuration: one YAML file drives every stage."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

TRIGGER_RE = re.compile(r"^[a-z0-9][a-z0-9_]{2,31}$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CharacterConfig(_Strict):
    # The token that will summon the character. Leave empty to derive one from `name`.
    trigger: str = ""
    # Optional human-readable name / hint for the captioner ("Mira, a cyberpunk courier").
    name: str = ""
    # Optional class noun ("woman", "robot", "anime girl"). Auto-detected when empty.
    class_word: str = ""
    # Free-text hints passed to the captioner (e.g. "the red scarf is part of her identity").
    notes: str = ""

    @field_validator("trigger")
    @classmethod
    def _check_trigger(cls, v: str) -> str:
        v = v.strip().lower()
        if v and not TRIGGER_RE.match(v):
            raise ValueError(
                "trigger must be 3-32 chars of [a-z0-9_] and start with a letter/digit, e.g. 'mira_k2'"
            )
        return v


class PrepareConfig(_Strict):
    min_side: int = 512          # short side every kept image must reach
    upscale_small: bool = True   # upscale images below min_side (instead of rejecting them) ...
    upscale_min_side: int = 128  # ... if their short side is at least this; smaller ones are still rejected
    max_side: int = 2048         # downscale (never upscale) to this long side
    max_aspect: float = 3.0      # reject panoramas / strips beyond this ratio
    min_images: int = 5          # stop if fewer than this survive (15-40 is the sweet spot)
    dedupe_threshold: int = 4    # perceptual-hash Hamming distance; 0 disables
    format: Literal["jpg", "png"] = "jpg"
    jpeg_quality: int = 95
    alpha_background: str = "#ffffff"  # transparent PNGs get composited onto this


class CaptionConfig(_Strict):
    # claude: Anthropic API (no GPU anywhere). local: Qwen3-VL on your own GPU (see `local:`).
    # qwen_modal: Qwen3-VL on a Modal GPU. existing: keep .txt captions next to your images (trigger is enforced).
    backend: Literal["claude", "local", "qwen_modal", "existing"] = "claude"
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    # Open-weights VLM for the local and qwen_modal backends. Krea 2's text encoder is Qwen3-VL, so
    # Qwen3-VL captions match its vocabulary. Use Qwen/Qwen3-VL-4B-Instruct on GPUs under ~10 GB.
    qwen_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    qwen_gpu: str = "L40S"
    # local only: auto picks bf16 with >= 22 GB of VRAM, otherwise NF4 4-bit (bitsandbytes).
    local_quantize: Literal["auto", "none", "8bit", "4bit"] = "auto"
    local_max_side: int = 1024      # images are downscaled to this long side before the VLM sees them
    profile_sample_size: int = 12   # images shown together to build the character profile
    concurrency: int = 4
    max_caption_words: int = 90
    # Omit fixed identity traits (face, eye colour...) so the trigger learns them.
    # Set false to describe everything (useful for very small / inconsistent datasets).
    omit_identity_traits: bool = True
    num_test_prompts: int = 8
    drop_flagged: bool = True       # drop images the captioner marks keep=false


class TrainConfig(_Strict):
    # modal: ai-toolkit on a Modal cloud GPU. local: ai-toolkit on your GPU (see `local:`). fal: managed trainer.
    backend: Literal["modal", "local", "fal"] = "modal"
    base_model: str = "krea/Krea-2-Raw"
    steps: Union[int, Literal["auto"]] = "auto"
    lr: float = 1e-4
    rank: int = 32
    alpha: int = 32
    batch_size: int = 1
    gradient_accumulation: int = 1
    optimizer: str = "adamw8bit"
    resolutions: list[int] = Field(default_factory=lambda: [512, 768, 1024])
    caption_dropout: float = 0.05
    timestep_type: str = "linear"
    save_every: int = 250
    sample_every: int = 250
    sample_steps: int = 30
    max_sample_prompts: int = 4   # prompts rendered at every sample_every step (Turbo eval uses all)
    sample_guidance: float = 3.5
    seed: int = 42
    # Memory settings. With train.backend=local, local.vram_preset fills in whichever of these you
    # do not set yourself, based on your GPU's VRAM.
    quantize: bool = False               # quantize the transformer + text encoder (needed under ~40 GB)
    # ai-toolkit qtype for the 12B transformer when quantize is on: qfloat8 (8-bit, ~12 GB of weights) or
    # uint4 (4-bit weight-only, ~6.6 GB, any CUDA GPU; what makes 12-16 GB cards work). The text encoder stays 8-bit.
    qtype: str = "qfloat8"
    cache_text_embeddings: bool = False  # encode captions once, then unload the 4B text encoder
    low_vram: Optional[bool] = None      # default: same as quantize
    layer_offloading: bool = False       # stream layers from system RAM (16 GB cards; slow, needs 64 GB+ RAM)
    layer_offloading_transformer_percent: float = 1.0
    layer_offloading_text_encoder_percent: float = 1.0
    gpu: str = "H100"
    timeout_hours: float = 6.0
    # fal only: learning rate override (fal recommends 3e-4..7e-4) and raw extra arguments.
    fal_learning_rate: float = 5e-4
    fal_extra_args: dict = Field(default_factory=dict)


class EvalConfig(_Strict):
    enabled: bool = True
    # auto: on your GPU when train.backend is local, otherwise on Modal.
    backend: Literal["auto", "modal", "local"] = "auto"
    model: str = "krea/Krea-2-Turbo"
    steps: int = 8
    guidance: float = 1.0        # Turbo is CFG-distilled: 1.0 == no CFG
    width: int = 1024
    height: int = 1024
    lora_strength: float = 1.0
    seed: int = 1234
    compare_baseline: bool = True  # also render each prompt without the LoRA
    gpu: str = "H100"
    extra_prompts: list[str] = Field(default_factory=list)


class ModalConfig(_Strict):
    app_name: str = "k2-lora"
    volume: str = "k2-lora-data"
    hf_secret: str = "huggingface"   # Modal secret that holds HF_TOKEN
    aitk_image: str = "ostris/aitoolkit:0.14.2"
    environment: Optional[str] = None


class LocalConfig(_Strict):
    """Your own NVIDIA GPU: ai-toolkit in its own Python environment, or in the official Docker image."""

    # native: an ai-toolkit checkout with its own venv (`k2lora setup-local` creates it).
    # docker: the official ostris/aitoolkit image (needs the NVIDIA Container Toolkit).
    runner: Literal["native", "docker"] = "native"
    aitk_dir: str = "~/ai-toolkit"
    aitk_ref: str = "512459554fec9f66efc3cad148b54cdebd530e98"  # ai-toolkit 0.14.2, the commit setup-local checks out
    python: str = ""                 # default: <aitk_dir>/venv/bin/python (Scripts\\python.exe on Windows)
    docker_image: str = "ostris/aitoolkit:0.14.2"
    docker_args: list[str] = Field(default_factory=list)  # extra `docker run` arguments
    hf_home: str = ""                # docker: host Hugging Face cache to mount (default $HF_HOME or ~/.cache/huggingface)
    gpu_index: int = 0               # which GPU (sets CUDA_VISIBLE_DEVICES)
    # auto: choose memory settings from detected VRAM. none: use the train.* values exactly as written.
    vram_preset: Literal["auto", "80gb", "48gb", "32gb", "24gb", "16gb", "12gb", "none"] = "auto"


class PipelineConfig(_Strict):
    project: str
    input_dir: str
    work_dir: str = "runs"
    character: CharacterConfig = Field(default_factory=CharacterConfig)
    prepare: PrepareConfig = Field(default_factory=PrepareConfig)
    caption: CaptionConfig = Field(default_factory=CaptionConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    modal: ModalConfig = Field(default_factory=ModalConfig)
    local: LocalConfig = Field(default_factory=LocalConfig)

    # Resolved at load time: directory that holds the YAML file.
    base_dir: Path = Field(default=Path("."), exclude=True)

    @field_validator("project")
    @classmethod
    def _check_project(cls, v: str) -> str:
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$", v):
            raise ValueError("project must be 1-64 chars of letters, digits, '_' or '-'")
        return v

    # ---- resolved paths -------------------------------------------------
    @property
    def input_path(self) -> Path:
        return _resolve(self.base_dir, self.input_dir)

    @property
    def run_dir(self) -> Path:
        return _resolve(self.base_dir, self.work_dir) / self.project

    @property
    def dataset_dir(self) -> Path:
        return self.run_dir / "dataset"

    @property
    def outputs_dir(self) -> Path:
        return self.run_dir / "outputs"

    @property
    def eval_backend(self) -> str:
        if self.eval.backend != "auto":
            return self.eval.backend
        return "local" if self.train.backend == "local" else "modal"


def _resolve(base: Path, p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = PipelineConfig(**raw)
    cfg.base_dir = path.resolve().parent
    return cfg


def default_config_yaml(project: str, input_dir: str, trigger: str = "", name: str = "") -> str:
    """A commented starter config written by `k2lora init`."""
    return f"""# k2lora pipeline config. Every key is optional except project + input_dir.
project: {project}
input_dir: {input_dir}
work_dir: runs

character:
  trigger: "{trigger}"        # token that summons the character; derived from name if empty
  name: "{name}"              # optional hint for the captioner
  class_word: ""              # optional, e.g. woman / robot / anime girl (auto-detected)
  notes: ""                   # optional hints, e.g. "the red scarf is part of her identity"

prepare:
  min_side: 512               # shorter images are upscaled to this (Lanczos) ...
  upscale_min_side: 128       # ... unless shorter than this: those are rejected. upscale_small: false rejects all < min_side
  max_side: 2048
  dedupe_threshold: 4

caption:
  backend: claude             # claude | local (Qwen3-VL on your GPU) | qwen_modal | existing
  model: claude-opus-5-5
  effort: medium
  qwen_model: Qwen/Qwen3-VL-8B-Instruct   # for local / qwen_modal
  omit_identity_traits: true  # let the trigger absorb fixed traits (face, eyes, ...)

train:
  backend: modal              # modal (cloud GPU) | local (your GPU) | fal (managed)
  base_model: krea/Krea-2-Raw # train on Raw ...
  steps: auto                 # ~100 steps/image, clamped to 1250..3000
  lr: 1.0e-4
  rank: 32
  gpu: H100                   # modal only

eval:
  enabled: true
  backend: auto               # auto (local if train.backend is local, else modal) | modal | local
  model: krea/Krea-2-Turbo    # ... run on Turbo (Krea's recommendation)
  steps: 8
  guidance: 1.0

local:                        # used by any stage set to `local`
  runner: native              # native (ai-toolkit venv, `k2lora setup-local`) | docker (ostris/aitoolkit image)
  aitk_dir: ~/ai-toolkit
  vram_preset: auto           # auto | 80gb | 48gb | 32gb | 24gb | 16gb | 12gb | none
  gpu_index: 0

modal:
  app_name: k2-lora
  volume: k2-lora-data
  hf_secret: huggingface      # `modal secret create huggingface HF_TOKEN=hf_...`
"""


def derive_trigger(name: str, project: str) -> str:
    """Make a rare-ish, tokenizer-friendly trigger such as 'mira_k2'."""
    base = re.sub(r"[^a-z0-9]+", "", (name or project).lower())[:12] or "chr"
    trig = f"{base}_k2"
    if not re.match(r"^[a-z0-9]", trig):
        trig = "c" + trig
    return trig
