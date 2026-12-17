"""Your own GPU: detection, VRAM presets, and starting k2lora.gpu modules next to ai-toolkit.

Two runners, chosen with `local.runner`:
  native  an ai-toolkit checkout with its own venv (created by `k2lora setup-local`)
  docker  the official ostris/aitoolkit image, the same one the Modal backend uses

Either way, k2lora's own process never imports torch. It starts `python -m k2lora.gpu.<module>`
inside the ai-toolkit environment, with PYTHONPATH pointing at a copy of the stdlib-only
k2lora.gpu package.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import PipelineConfig

AITK_REPO = "https://github.com/ostris/ai-toolkit.git"
TORCH_INSTALL = ["torch==2.13.0", "torchvision==0.28.0", "torchaudio==2.11.0",
                 "--index-url", "https://download.pytorch.org/whl/cu130"]
MIN_DRIVER_CU130 = 580  # CUDA 13 wheels (ai-toolkit's pinned torch and the Docker image) need driver >= 580
DOCKER_AITK_DIR = "/app/ai-toolkit"
IS_WINDOWS = os.name == "nt"


# ----------------------------------------------------------------------------- GPU detection
@dataclass
class GPUInfo:
    index: int
    name: str
    total_gib: float
    driver: str

    @property
    def driver_major(self) -> int:
        try:
            return int(self.driver.split(".")[0])
        except ValueError:
            return 0

    def __str__(self) -> str:
        return f"GPU {self.index}: {self.name}, {self.total_gib:.0f} GB, driver {self.driver}"


def detect_gpus() -> list[GPUInfo]:
    """Query nvidia-smi; an empty list means no usable NVIDIA GPU or driver."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[0].isdigit():
            try:
                gpus.append(GPUInfo(int(parts[0]), parts[1], float(parts[2]) / 1024, parts[3]))
            except ValueError:
                continue
    return gpus


def gpu_for(cfg: PipelineConfig) -> Optional[GPUInfo]:
    return next((g for g in detect_gpus() if g.index == cfg.local.gpu_index), None)


# ----------------------------------------------------------------------------- VRAM presets
# Starting points for Krea 2 (12B transformer, ~23 GB in bf16, + Qwen3-VL-4B text encoder). They use
# ai-toolkit features (8-bit qfloat8 or 4-bit uint4 weight-only quantization, low_vram parking on the CPU,
# cached text embeddings) but are not measured by k2lora; watch the first run and adjust. Any train.*
# key you set yourself wins over the preset. If a card still runs out of memory, layer_offloading
# streams the transformer from system RAM (slow).
_LOW = {"quantize": True, "low_vram": True, "cache_text_embeddings": True}
VRAM_PRESETS: dict[str, dict] = {
    "80gb": {},
    "48gb": {"cache_text_embeddings": True},
    "32gb": {"quantize": True, "cache_text_embeddings": True},
    "24gb": dict(_LOW),                                         # ai-toolkit's own 24 GB recipe (8-bit)
    "16gb": {**_LOW, "qtype": "uint4"},                         # ~6.6 GB of transformer weights
    "12gb": {**_LOW, "qtype": "uint4", "resolutions": [512, 768]},
}
_TIERS = [(70, "80gb"), (40, "48gb"), (28, "32gb"), (20, "24gb"), (14, "16gb"), (11, "12gb")]


def preset_for_vram(total_gib: float) -> Optional[str]:
    return next((name for floor, name in _TIERS if total_gib >= floor), None)


def apply_vram_preset(cfg: PipelineConfig, gpu: Optional[GPUInfo]) -> tuple[PipelineConfig, str]:
    """Return a copy of cfg whose train.* memory settings fit the GPU, and the preset name."""
    name = cfg.local.vram_preset
    if name == "none":
        return cfg, "none"
    if name == "auto":
        if gpu is None:
            raise RuntimeError(
                f"no NVIDIA GPU with index {cfg.local.gpu_index} found by nvidia-smi. Install the NVIDIA driver, "
                "or set local.vram_preset (80gb / 48gb / 32gb / 24gb / 16gb) yourself.")
        name = preset_for_vram(gpu.total_gib)
        if name is None:
            raise RuntimeError(
                f"{gpu.name} has {gpu.total_gib:.0f} GB of VRAM; the smallest preset (12gb: 4-bit transformer) needs "
                "about 11 GB. Try local.vram_preset: 12gb with train.layer_offloading: true (slow, needs plenty of "
                "system RAM), or train.backend: modal (captioning can stay local).")
    explicit = cfg.train.model_fields_set
    updates = {k: v for k, v in VRAM_PRESETS[name].items() if k not in explicit}
    train = cfg.train.model_copy(update=updates)
    return cfg.model_copy(update={"train": train}), name


def vlm_quantization(setting: str, gpu: Optional[GPUInfo]) -> str:
    """bf16 needs ~20 GB for Qwen3-VL-8B with a dozen images in one request; NF4 fits in ~8 GB."""
    if setting != "auto":
        return setting
    if gpu is None:
        raise RuntimeError("no NVIDIA GPU found by nvidia-smi; set caption.local_quantize, or use caption.backend: claude")
    return "none" if gpu.total_gib >= 22 else "4bit"


# ----------------------------------------------------------------------------- runtime copy
def build_runtime(base: Path) -> Path:
    """Copy k2lora/gpu (stdlib-only) into base/<content hash>/k2lora and return the folder for PYTHONPATH."""
    src = Path(__file__).resolve().parent / "gpu"
    files = sorted(src.glob("*.py"))
    digest = hashlib.sha1(b"".join(f.name.encode() + f.read_bytes() for f in files)).hexdigest()[:12]
    root = base / digest
    pkg = root / "k2lora"
    if not (pkg / "gpu" / "aitk_runner.py").exists():
        tmp = base / f".{digest}.{os.getpid()}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "k2lora" / "gpu").mkdir(parents=True)
        (tmp / "k2lora" / "__init__.py").write_text('"""k2lora GPU runtime, copied by the k2lora CLI."""\n')
        for f in files:
            shutil.copy2(f, tmp / "k2lora" / "gpu" / f.name)
        try:
            os.replace(tmp, root)
        except OSError:  # another process built it first
            shutil.rmtree(tmp, ignore_errors=True)
    return root


# ----------------------------------------------------------------------------- launcher
@dataclass
class Mount:
    host: Path
    container: str
    read_only: bool = False


class LocalEnv:
    """Builds the command line that runs a k2lora.gpu module in the ai-toolkit environment."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.lc = cfg.local

    # -------------------------------------------------------------- paths
    @property
    def docker(self) -> bool:
        return self.lc.runner == "docker"

    @property
    def aitk_dir(self) -> Path:
        p = Path(self.lc.aitk_dir).expanduser()
        return p if p.is_absolute() else (self.cfg.base_dir / p).resolve()

    @property
    def venv_python(self) -> Path:
        return self.aitk_dir / "venv" / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")

    @property
    def python(self) -> str:
        if self.lc.python:
            return str(Path(self.lc.python).expanduser())
        return str(self.venv_python)

    @property
    def aitk_ref_dir(self) -> str:
        """The ai-toolkit folder as the runner sees it."""
        return DOCKER_AITK_DIR if self.docker else str(self.aitk_dir)

    @property
    def hf_home(self) -> Path:
        if self.lc.hf_home:
            return Path(self.lc.hf_home).expanduser()
        if os.environ.get("HF_HOME"):
            return Path(os.environ["HF_HOME"]).expanduser()
        return Path.home() / ".cache" / "huggingface"

    def runtime(self) -> Path:
        return build_runtime(self.cfg.run_dir / ".k2lora_runtime")

    def ref(self, path: Path, mounts: list[Mount]) -> str:
        """A host path as the runner sees it (the same path natively; under a mount point in Docker)."""
        path = Path(path).resolve()
        if not self.docker:
            return str(path)
        for m in mounts:
            try:
                rel = path.relative_to(m.host.resolve())
            except ValueError:
                continue
            return f"{m.container}/{rel.as_posix()}" if str(rel) != "." else m.container
        raise ValueError(f"{path} is not inside any Docker mount")

    # -------------------------------------------------------------- commands
    def command(self, module_args: list[str], mounts: list[Mount] = (), *, name: str = "",
                interactive: bool = False) -> tuple[list[str], dict, Optional[str]]:
        """(argv, env, cwd) for `python -m <module_args...>` in the ai-toolkit environment."""
        runtime = self.runtime()
        env = os.environ.copy()
        if self.docker:
            hf = self.hf_home
            hf.mkdir(parents=True, exist_ok=True)  # must exist, or Docker creates it owned by root
            cmd = ["docker", "run", "--rm", "--init", "--ipc=host", "--gpus", f"device={self.lc.gpu_index}"]
            if name:
                cmd += ["--name", name]
            if interactive:
                cmd.append("-i")
            all_mounts = [Mount(runtime, "/opt/k2lora", True), Mount(hf, "/cache/hf"), *mounts]
            for m in all_mounts:
                cmd += ["-v", f"{m.host.resolve()}:{m.container}" + (":ro" if m.read_only else "")]
            cmd += ["-e", "HF_HOME=/cache/hf", "-e", "PYTHONPATH=/opt/k2lora", "-e", "PYTHONUNBUFFERED=1",
                    "-e", "DISABLE_TELEMETRY=YES", "-w", DOCKER_AITK_DIR]
            if env.get("HF_TOKEN"):
                cmd += ["-e", "HF_TOKEN"]  # value comes from this process's environment, not the command line
            if hasattr(os, "getuid"):
                # write files as you, not root; HOME must be writable for caches
                cmd += ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
            cmd += [*self.lc.docker_args, self.lc.docker_image, "python", "-m", *module_args]
            return cmd, env, None
        env["PYTHONPATH"] = str(runtime) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # so the index matches nvidia-smi
        env["CUDA_VISIBLE_DEVICES"] = str(self.lc.gpu_index)
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("DISABLE_TELEMETRY", "YES")
        return [self.python, "-m", *module_args], env, str(self.aitk_dir)

    def problems(self) -> list[tuple[str, str]]:
        """(what is wrong, how to fix it) for the configured runner, without starting anything."""
        out = []
        if self.docker:
            if not shutil.which("docker"):
                out.append(("docker not found", "install Docker and the NVIDIA Container Toolkit"))
            else:
                r = subprocess.run(["docker", "image", "inspect", self.lc.docker_image], capture_output=True)
                if r.returncode != 0:
                    out.append((f"image {self.lc.docker_image} not pulled", "run `k2lora setup-local` (docker pull)"))
        else:
            if not (self.aitk_dir / "run.py").exists():
                out.append((f"ai-toolkit not found in {self.aitk_dir}", "run `k2lora setup-local`, or set local.aitk_dir"))
            if not Path(self.python).exists():
                out.append((f"python not found: {self.python}", "run `k2lora setup-local`, or set local.python"))
        return out


# ----------------------------------------------------------------------------- setup-local
def setup_steps(cfg: PipelineConfig, base_python: str = "") -> list[tuple[str, list[str], Optional[str]]]:
    """(description, argv, cwd) to install ai-toolkit for local runs. Nothing runs here."""
    env = LocalEnv(cfg)
    if env.docker:
        return [("pull the ai-toolkit image", ["docker", "pull", cfg.local.docker_image], None)]
    steps: list[tuple[str, list[str], Optional[str]]] = []
    d = env.aitk_dir
    if not d.exists():
        steps.append(("clone ai-toolkit", ["git", "clone", AITK_REPO, str(d)], None))
        steps.append((f"check out the tested commit {cfg.local.aitk_ref[:12]}",
                      ["git", "-c", "advice.detachedHead=false", "checkout", cfg.local.aitk_ref], str(d)))
    if cfg.local.python:
        return steps  # you manage that environment yourself
    py = str(env.venv_python)
    if not env.venv_python.exists():
        steps.append(("create a venv for ai-toolkit", [base_python or sys.executable, "-m", "venv", str(d / "venv")], None))
    steps.append(("upgrade pip", [py, "-m", "pip", "install", "--upgrade", "pip"], None))
    steps.append(("install PyTorch 2.13 (CUDA 13 wheels)", [py, "-m", "pip", "install", "--no-cache-dir", *TORCH_INSTALL], None))
    steps.append(("install ai-toolkit requirements", [py, "-m", "pip", "install", "-r", "requirements.txt"], str(d)))
    return steps
