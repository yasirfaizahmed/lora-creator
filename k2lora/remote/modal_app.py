"""Modal app: every GPU step of the pipeline runs here, never on your machine.

Functions
  check_setup   CPU   verify the image, HF token and gated-model access before paying for a GPU
  train         GPU   run ostris/ai-toolkit (arch=krea2) on Krea 2 Raw
  evaluate      GPU   render test prompts on Krea 2 Turbo with / without the LoRA (ai-toolkit inference engine)
  QwenCaptioner GPU   optional open-weights captioner (Qwen3-VL) for caption.backend=qwen_modal

Storage (Modal Volumes)
  <data volume>   /data   runs/<project>/<run_id>/{dataset,aitk_config.yaml,output,eval,train.log,status.json}
  <cache volume>  /cache  Hugging Face cache, so 12B weights download once

This module is imported inside the container too, so it may only import stdlib, modal and k2lora.gpu
(itself stdlib-only) at top level. The GPU logic lives in k2lora/gpu and is shared with local mode.
Names come from env vars that the k2lora CLI sets from your config before deploying; they are copied
into the image env so the container sees the same values.
"""

import os
import threading

import modal

from k2lora.gpu import aitk_runner, vlm

APP_NAME = os.environ.get("K2LORA_MODAL_APP", "k2-lora")
DATA_VOLUME = os.environ.get("K2LORA_DATA_VOLUME", "k2-lora-data")
CACHE_VOLUME = os.environ.get("K2LORA_CACHE_VOLUME", f"{DATA_VOLUME}-cache")
AITK_IMAGE = os.environ.get("K2LORA_AITK_IMAGE", "ostris/aitoolkit:0.14.2")
HF_SECRET = os.environ.get("K2LORA_HF_SECRET", "huggingface")

DATA = "/data"
CACHE = "/cache"
AITK_DIR = "/app/ai-toolkit"  # where the official ostris/aitoolkit image keeps the code

image = (
    # The official ai-toolkit image (torch 2.13 / CUDA 13 wheels, flash-attn, pinned deps). Modal hosts run
    # driver 580 / CUDA 13, which these wheels need. Ubuntu 24.04 marks system Python as externally managed,
    # so allow Modal to pip-install its client into it.
    modal.Image.from_registry(
        AITK_IMAGE,
        setup_dockerfile_commands=[
            "ENV PIP_BREAK_SYSTEM_PACKAGES=1",
            "RUN rm -f /usr/lib/python3*/EXTERNALLY-MANAGED || true",
        ],
    )
    .env(
        {
            "K2LORA_MODAL_APP": APP_NAME,
            "K2LORA_DATA_VOLUME": DATA_VOLUME,
            "K2LORA_CACHE_VOLUME": CACHE_VOLUME,
            "K2LORA_AITK_IMAGE": AITK_IMAGE,
            "K2LORA_HF_SECRET": HF_SECRET,
            "HF_HOME": f"{CACHE}/hf",
            "PYTHONUNBUFFERED": "1",
            "DISABLE_TELEMETRY": "YES",
        }
    )
    .add_local_python_source("k2lora")
)

data_vol = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
cache_vol = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
hf_secret = modal.Secret.from_name(HF_SECRET, required_keys=["HF_TOKEN"])

app = modal.App(APP_NAME, image=image, include_source=False)
VOLUMES = {DATA: data_vol, CACHE: cache_vol}


# ----------------------------------------------------------------------------- helpers
class _PeriodicCommit:
    """Commit the data volume every `every` seconds so the local CLI can watch progress."""

    def __init__(self, every: float = 180.0):
        self.every = every
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.every):
            try:
                data_vol.commit()
            except Exception as e:  # never let bookkeeping kill a training run
                print(f"[k2lora] volume commit failed (will retry): {e}", flush=True)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=5)
        data_vol.commit()
        try:
            cache_vol.commit()  # persist downloaded weights for the next run
        except Exception as e:
            print(f"[k2lora] cache volume commit failed: {e}", flush=True)


# ----------------------------------------------------------------------------- functions
@app.function(volumes=VOLUMES, secrets=[hf_secret], timeout=900)
def check_setup(models: list[str]) -> dict:
    """Cheap CPU check: image contents + Hugging Face access to the (gated) Krea 2 repos."""
    return aitk_runner.check(AITK_DIR, models)


@app.function(gpu="H100", volumes=VOLUMES, secrets=[hf_secret], timeout=6 * 3600)
def train(run_rel: str) -> dict:
    """Train with ai-toolkit using <run>/aitk_config.yaml (paths inside it point at /data/...)."""
    data_vol.reload()
    run_dir = f"{DATA}/{run_rel}"
    cfg_path = f"{run_dir}/aitk_config.yaml"
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"{cfg_path} not found on volume {DATA_VOLUME}")
    with _PeriodicCommit():
        status = aitk_runner.run_training(cfg_path, run_dir, AITK_DIR)
    if status["state"] != "done":
        raise RuntimeError(f"ai-toolkit exited with code {status.get('returncode')}; see {run_rel}/train.log")
    return status


@app.function(gpu="H100", volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def evaluate(run_rel: str, lora_rel: str, prompts: list[str], settings: dict) -> dict:
    """Render prompts on Krea 2 Turbo with the LoRA (and optionally without) via ai-toolkit's inference engine."""
    data_vol.reload()
    run_dir = f"{DATA}/{run_rel}"
    request = {"lora_path": f"{DATA}/{lora_rel}", "lora_label": lora_rel, "prompts": prompts, "settings": settings,
               "eval_dir": f"{run_dir}/eval", "job_folder": "/tmp/k2lora_engine"}
    try:
        return aitk_runner.run_eval(request, AITK_DIR)
    finally:
        data_vol.commit()


@app.cls(gpu="L40S", volumes={CACHE: cache_vol}, secrets=[hf_secret], timeout=3600, scaledown_window=120)
class QwenCaptioner:
    """Open-weights captioner (Qwen3-VL) for caption.backend = qwen_modal."""

    model_id: str = modal.parameter(default="Qwen/Qwen3-VL-8B-Instruct")

    @modal.enter()
    def load(self):
        self.runner = vlm.VLMRunner(self.model_id, "none")

    @modal.method()
    def generate(self, requests: list[dict]) -> list[str]:
        return self.runner.generate(requests)
