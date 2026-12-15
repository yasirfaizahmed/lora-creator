"""Modal app: every GPU step of the pipeline runs here, never on your machine.

Functions
  check_setup   CPU   verify the image, HF token and gated-model access before paying for a GPU
  train         GPU   run ostris/ai-toolkit (arch=krea2) on Krea 2 Raw
  evaluate      GPU   render test prompts on Krea 2 Turbo with / without the LoRA (ai-toolkit inference engine)
  QwenCaptioner GPU   optional open-weights captioner (Qwen3-VL) for caption.backend=qwen_modal

Storage (Modal Volumes)
  <data volume>   /data   runs/<project>/<run_id>/{dataset,aitk_config.yaml,output,eval,train.log,status.json}
  <cache volume>  /cache  Hugging Face cache, so 12B weights download once

This module is imported inside the container too, so it may only import stdlib + modal at top level.
Names come from env vars that the k2lora CLI sets from your config before deploying; they are copied
into the image env so the container sees the same values.
"""

import json
import os
import re
import subprocess
import threading
import time

import modal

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
def _write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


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


_STEP_RE = re.compile(r"(\d+)/(\d+) \[")
_LOSS_RE = re.compile(r"loss:\s*([0-9.eE+-]+)")


def _run_streaming(cmd: list[str], log_path: str, on_line=None) -> int:
    """Run a command, tee stdout/stderr (incl. tqdm '\\r' updates) to stdout and a log file."""
    proc = subprocess.Popen(cmd, cwd=AITK_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ.copy())
    buf = b""
    with open(log_path, "ab") as log:
        while True:
            chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for raw in parts:
                if not raw.strip():
                    continue
                line = raw.decode("utf-8", "replace")
                print(line, flush=True)
                log.write(raw + b"\n")
                if on_line:
                    on_line(line)
            log.flush()
        if buf.strip():
            log.write(buf + b"\n")
    return proc.wait()


# ----------------------------------------------------------------------------- functions
@app.function(volumes=VOLUMES, secrets=[hf_secret], timeout=900)
def check_setup(models: list[str]) -> dict:
    """Cheap CPU check: image contents + Hugging Face access to the (gated) Krea 2 repos."""
    report: dict = {"aitk_dir": os.path.isdir(AITK_DIR), "krea2_arch": False, "models": {}}
    report["krea2_arch"] = os.path.isdir(f"{AITK_DIR}/extensions_built_in/diffusion_models/krea2")
    try:
        with open(f"{AITK_DIR}/version.py") as f:
            report["aitk_version"] = f.read().strip()
    except OSError:
        report["aitk_version"] = None
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for repo in models:
        try:
            files = [s.rfilename for s in api.model_info(repo, files_metadata=False).siblings or []]
            report["models"][repo] = {"ok": True, "safetensors": [f for f in files if f.endswith(".safetensors")][:6]}
        except Exception as e:
            report["models"][repo] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
    return report


@app.function(gpu="H100", volumes=VOLUMES, secrets=[hf_secret], timeout=6 * 3600)
def train(run_rel: str) -> dict:
    """Train with ai-toolkit using <run>/aitk_config.yaml (paths inside it point at /data/...)."""
    data_vol.reload()
    run_dir = f"{DATA}/{run_rel}"
    cfg_path = f"{run_dir}/aitk_config.yaml"
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"{cfg_path} not found on volume {DATA_VOLUME}")
    import yaml  # available in the ai-toolkit image

    with open(cfg_path) as f:
        total_steps = int(yaml.safe_load(f)["config"]["process"][0]["train"]["steps"])
    status_path = f"{run_dir}/status.json"
    status = {"state": "running", "step": 0, "total": total_steps, "loss": None, "started": time.time(), "updated": time.time()}
    _write_json(status_path, status)
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        status["gpu"] = gpu
        print(f"[k2lora] GPU: {gpu}", flush=True)
    except Exception:
        pass

    last_write = [0.0]

    def on_line(line: str):
        m = _STEP_RE.search(line)
        if m and int(m.group(2)) == total_steps:  # the training bar, not a sampling / latent-caching bar
            status["step"] = int(m.group(1))
            lm = _LOSS_RE.search(line)
            if lm:
                status["loss"] = float(lm.group(1))
        now = time.time()
        if now - last_write[0] > 15:
            status["updated"] = now
            _write_json(status_path, status)
            last_write[0] = now

    with _PeriodicCommit():
        rc = _run_streaming(["python", "run.py", cfg_path], f"{run_dir}/train.log", on_line)
        status.update(state="done" if rc == 0 else "failed", returncode=rc, updated=time.time())
        _write_json(status_path, status)
    if rc != 0:
        raise RuntimeError(f"ai-toolkit exited with code {rc}; see {run_rel}/train.log")
    return status


@app.function(gpu="H100", volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def evaluate(run_rel: str, lora_rel: str, prompts: list[str], settings: dict) -> dict:
    """Render prompts on Krea 2 Turbo with the LoRA (and optionally without) via ai-toolkit's inference engine."""
    import shutil
    import urllib.error
    import urllib.request

    data_vol.reload()
    run_dir = f"{DATA}/{run_rel}"
    lora_path = f"{DATA}/{lora_rel}"
    if not os.path.exists(lora_path):
        raise FileNotFoundError(lora_path)
    eval_dir = f"{run_dir}/eval"
    os.makedirs(eval_dir, exist_ok=True)
    job_folder = "/tmp/k2lora_engine"
    os.makedirs(job_folder, exist_ok=True)
    engine_cfg = f"{job_folder}/engine.yaml"
    with open(engine_cfg, "w") as f:
        json.dump(  # JSON is valid YAML
            {"job": "extension", "config": {"name": "k2lora_engine", "process": [
                {"type": "InferenceEngine", "device": "cuda", "engine": {"job_folder": job_folder}}]}},
            f,
        )
    proc = subprocess.Popen(["python", "run.py", engine_cfg], cwd=AITK_DIR)
    try:
        endpoint = f"{job_folder}/engine.json"
        deadline = time.time() + 900
        while not os.path.exists(endpoint):
            if proc.poll() is not None:
                raise RuntimeError(f"inference engine exited early with code {proc.returncode}")
            if time.time() > deadline:
                raise TimeoutError("inference engine did not start")
            time.sleep(2)
        time.sleep(1)
        with open(endpoint) as f:
            ep = json.load(f)
        base = f"http://{ep.get('host', '127.0.0.1')}:{ep['port']}"
        headers = {"Content-Type": "application/json", "X-Engine-Token": ep["token"]}

        q = bool(settings.get("quantize", False))
        model = {"arch": "krea2", "name_or_path": settings["model"], "quantize": q, "quantize_te": q, "low_vram": False}
        variants = [("lora", {**model, "loras": [{"path": lora_path, "strength": float(settings.get("lora_strength", 1.0))}]})]
        if settings.get("compare_baseline", True):
            variants.append(("base", model))

        results = []
        for tag, mdl in variants:  # one model configuration at a time avoids hot-swapping per prompt
            for i, prompt in enumerate(prompts):
                sample = {
                    "prompt": prompt,
                    "width": int(settings["width"]),
                    "height": int(settings["height"]),
                    "num_inference_steps": int(settings["steps"]),
                    "guidance_scale": float(settings["guidance"]),
                    "seed": int(settings["seed"]) + i,
                    "output_ext": "png",
                }
                req = urllib.request.Request(f"{base}/generate", data=json.dumps(
                    {"model": mdl, "sample": sample, "wait": True}).encode(), headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=3600) as r:
                        info = json.load(r)
                except urllib.error.HTTPError as e:
                    info = json.loads(e.read() or b"{}")
                    info.setdefault("status", "error")
                rec = {"variant": tag, "index": i, "prompt": prompt, "seed": sample["seed"],
                       "status": info.get("status"), "error": info.get("error")}
                if info.get("status") == "done" and info.get("results"):
                    src = info["results"][0]["path"]
                    dst = f"{eval_dir}/{tag}_{i:02d}{os.path.splitext(src)[1]}"
                    shutil.copy(src, dst)
                    rec["file"] = os.path.basename(dst)
                print(f"[k2lora] eval {tag} #{i}: {rec['status']} {rec.get('error') or ''}", flush=True)
                results.append(rec)
        index = {"settings": settings, "lora": lora_rel, "results": results}
        _write_json(f"{eval_dir}/index.json", index)
        data_vol.commit()
        return index
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.cls(gpu="L40S", volumes={CACHE: cache_vol}, secrets=[hf_secret], timeout=3600, scaledown_window=120)
class QwenCaptioner:
    """Open-weights captioner (Qwen3-VL) for caption.backend = qwen_modal."""

    model_id: str = modal.parameter(default="Qwen/Qwen3-VL-8B-Instruct")

    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    @modal.method()
    def generate(self, requests: list[dict]) -> list[str]:
        import io

        import torch
        from PIL import Image

        outs = []
        for req in requests:
            images = [Image.open(io.BytesIO(b)).convert("RGB") for b in req["images"]]
            messages = [
                {"role": "system", "content": [{"type": "text", "text": req["system"]}]},
                {"role": "user", "content": [*({"type": "image", "image": im} for im in images),
                                             {"type": "text", "text": req["text"]}]},
            ]
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(self.model.device)
            with torch.inference_mode():
                gen = self.model.generate(**inputs, max_new_tokens=2048, do_sample=False)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
            text = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            outs.append(text.split("</think>")[-1].strip())
        return outs
