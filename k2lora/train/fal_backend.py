"""Managed alternative: fal.ai's hosted Krea 2 trainer (no infrastructure, billed per step).

Verified parts of the endpoint contract (fal docs): input `images_data_url` (a zip),
`steps`, `learning_rate`; output `lora_file`. The zip carries image + same-name .txt
caption pairs, the convention fal trainers use. Anything else the endpoint accepts can
be passed through `train.fal_extra_args` in the config. Credentials: FAL_KEY.
"""

from __future__ import annotations

import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from ..config import PipelineConfig

log = logging.getLogger(__name__)

FAL_TRAINER = "fal-ai/krea-2-trainer"


class FalBackend:
    def __init__(self, cfg: PipelineConfig):
        import fal_client

        self.fal = fal_client
        self.cfg = cfg

    def build_zip(self, dataset_dir: Path, zip_path: Path) -> Path:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(dataset_dir.iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".txt"} and not p.name.startswith("."):
                    z.write(p, arcname=p.name)
        return zip_path

    def launch_training(self, dataset_dir: Path, work_dir: Path, steps: int) -> str:
        zip_path = self.build_zip(dataset_dir, work_dir / "fal_dataset.zip")
        url = self.fal.upload_file(zip_path)
        args = {"images_data_url": url, "steps": steps, "learning_rate": self.cfg.train.fal_learning_rate}
        args.update(self.cfg.train.fal_extra_args)
        handle = self.fal.submit(FAL_TRAINER, arguments=args)
        log.info("fal request %s submitted (%d steps)", handle.request_id, steps)
        return handle.request_id

    def poll(self, request_id: str) -> tuple[str, Optional[object]]:
        try:
            st = self.fal.status(FAL_TRAINER, request_id, with_logs=False)
        except Exception as e:
            return "failed", f"{type(e).__name__}: {e}"
        if isinstance(st, self.fal.Completed):
            try:
                return "done", self.fal.result(FAL_TRAINER, request_id)
            except Exception as e:
                return "failed", f"{type(e).__name__}: {e}"
        return "running", {"queue_position": getattr(st, "position", None)}

    def cancel(self, request_id: str) -> None:
        self.fal.cancel(FAL_TRAINER, request_id)

    @staticmethod
    def lora_url(result: dict) -> str:
        lf = result.get("lora_file") if isinstance(result, dict) else None
        if isinstance(lf, dict):
            lf = lf.get("url")
        if not lf:
            raise RuntimeError(f"fal result has no lora_file: {result}")
        return lf

    def download(self, result: dict, dest: Path, name: str) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / f"{name}.safetensors"
        with urllib.request.urlopen(self.lora_url(result), timeout=600) as r, open(target, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        return target
