"""Client side of the Modal backend: deploy, upload, launch, watch, download, evaluate.

Training is launched with `Function.spawn`, and the call id is saved in state.json.
A run therefore keeps going if your laptop sleeps or the CLI exits; `k2lora status`
and `k2lora train` pick the same run back up.
"""

from __future__ import annotations

import importlib
import io
import json
import logging
import os
from pathlib import Path
from typing import Iterable, Optional

from ..config import PipelineConfig
from .aitk_config import model_options

log = logging.getLogger(__name__)


def _set_env(cfg: PipelineConfig) -> None:
    m = cfg.modal
    os.environ["K2LORA_MODAL_APP"] = m.app_name
    os.environ["K2LORA_DATA_VOLUME"] = m.volume
    os.environ["K2LORA_CACHE_VOLUME"] = f"{m.volume}-cache"
    os.environ["K2LORA_AITK_IMAGE"] = m.aitk_image
    os.environ["K2LORA_HF_SECRET"] = m.hf_secret


class ModalBackend:
    def __init__(self, cfg: PipelineConfig):
        import modal

        self.modal = modal
        self.cfg = cfg
        self.env = cfg.modal.environment
        _set_env(cfg)
        self.volume = modal.Volume.from_name(cfg.modal.volume, create_if_missing=True, environment_name=self.env)

    # ---------------------------------------------------------------- deploy / lookup
    def deploy(self) -> None:
        from ..remote import modal_app

        modal_app = importlib.reload(modal_app)  # pick up env-driven names
        with self.modal.enable_output():
            modal_app.app.deploy(name=self.cfg.modal.app_name, environment_name=self.env)

    def _fn(self, name: str, **opts):
        fn = self.modal.Function.from_name(self.cfg.modal.app_name, name, environment_name=self.env)
        return fn.with_options(**opts) if opts else fn

    def check_setup(self) -> dict:
        models = [self.cfg.train.base_model]
        if self.cfg.eval.enabled:
            models.append(self.cfg.eval.model)
        return self._fn("check_setup").remote(models)

    # ---------------------------------------------------------------- data in
    def upload_run(self, run_rel: str, dataset_dir: Path, aitk_yaml: str, include_dataset: bool = True) -> None:
        files = [p for p in sorted(dataset_dir.iterdir()) if p.is_file() and not p.name.startswith(".")] if include_dataset else []
        log.info("uploading %d dataset files to modal volume %s:/%s", len(files), self.cfg.modal.volume, run_rel)
        with self.volume.batch_upload(force=True) as batch:
            for p in files:
                batch.put_file(p, f"/{run_rel}/dataset/{p.name}")
            batch.put_file(io.BytesIO(aitk_yaml.encode("utf-8")), f"/{run_rel}/aitk_config.yaml")

    def upload_file(self, local: Path, remote: str) -> None:
        with self.volume.batch_upload(force=True) as batch:
            batch.put_file(local, remote)

    # ---------------------------------------------------------------- training
    def launch_training(self, run_rel: str) -> str:
        t = self.cfg.train
        call = self._fn("train", gpu=t.gpu, timeout=int(t.timeout_hours * 3600)).spawn(run_rel)
        return call.object_id

    def poll(self, call_id: str) -> tuple[str, Optional[object]]:
        """('running', None) | ('done', result) | ('failed', error_message)."""
        call = self.modal.FunctionCall.from_id(call_id)
        try:
            return "done", call.get(timeout=0)
        except self.modal.exception.TimeoutError:
            return "running", None
        except Exception as e:
            return "failed", f"{type(e).__name__}: {e}"

    def cancel(self, call_id: str) -> None:
        self.modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)

    # ---------------------------------------------------------------- data out
    def read_bytes(self, path: str) -> Optional[bytes]:
        try:
            return b"".join(self.volume.read_file(path))
        except Exception:
            return None

    def read_status(self, run_rel: str) -> dict:
        raw = self.read_bytes(f"/{run_rel}/status.json")
        return json.loads(raw) if raw else {}

    def tail_log(self, run_rel: str, lines: int = 20) -> str:
        raw = self.read_bytes(f"/{run_rel}/train.log") or b""
        return "\n".join(raw.decode("utf-8", "replace").splitlines()[-lines:])

    def list_files(self, prefix: str) -> list[str]:
        from modal.types import FileEntryType

        try:
            entries = self.volume.listdir(prefix, recursive=True)
        except Exception:
            return []
        return [e.path.lstrip("/") for e in entries if e.type == FileEntryType.FILE]

    def download(self, run_rel: str, dest: Path, include_checkpoints: bool = False) -> list[Path]:
        """Fetch the final LoRA, samples, logs and eval images. Optimizer state and caches are skipped."""
        wanted: list[str] = []
        for path in self.list_files(f"/{run_rel}"):
            rel = path[len(run_rel) :].lstrip("/")
            if rel.startswith("dataset/") or "_latent_cache" in rel or rel.endswith((".pt", ".tmp")):
                continue
            if rel.endswith(".safetensors") and is_checkpoint(rel) and not include_checkpoints:
                continue
            wanted.append(rel)
        out: list[Path] = []
        for rel in wanted:
            target = dest / rel
            if target.exists() and rel.endswith((".safetensors", ".jpg", ".png")):
                out.append(target)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as f:
                for chunk in self.volume.read_file(f"/{run_rel}/{rel}"):
                    f.write(chunk)
            out.append(target)
        return out

    def find_final_lora(self, run_rel: str, name: str) -> Optional[str]:
        files = self.list_files(f"/{run_rel}/output")
        final = [f for f in files if f.endswith(f"/{name}.safetensors")]
        if final:
            return final[0]
        ckpts = sorted(f for f in files if f.endswith(".safetensors") and is_checkpoint(f))
        return ckpts[-1] if ckpts else None

    # ---------------------------------------------------------------- evaluation
    def evaluate(self, run_rel: str, lora_rel: str, prompts: Iterable[str]) -> dict:
        e = self.cfg.eval
        settings = {
            "model": e.model, "steps": e.steps, "guidance": e.guidance, "width": e.width, "height": e.height,
            "seed": e.seed, "lora_strength": e.lora_strength, "compare_baseline": e.compare_baseline,
            "model_options": model_options(self.cfg.train),
        }
        return self._fn("evaluate", gpu=e.gpu).remote(run_rel, lora_rel, list(prompts), settings)


def is_checkpoint(path: str) -> bool:
    """ai-toolkit names intermediate saves <name>_000000250.safetensors."""
    stem = Path(path).stem
    tail = stem.rsplit("_", 1)[-1]
    return tail.isdigit() and len(tail) == 9
