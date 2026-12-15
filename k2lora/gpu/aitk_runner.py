"""Drive ostris/ai-toolkit: training, Krea 2 Turbo evaluation, environment check.

Runs wherever ai-toolkit is installed: the Modal container, a local venv, or the official
Docker image. Clients poll <run>/status.json for progress.

  python -m k2lora.gpu.aitk_runner train --config <run>/aitk_config.yaml --run-dir <run> --aitk-dir <ai-toolkit>
  python -m k2lora.gpu.aitk_runner eval  --request <run>/eval/request.json --aitk-dir <ai-toolkit>
  python -m k2lora.gpu.aitk_runner check --aitk-dir <ai-toolkit> [--model krea/Krea-2-Raw ...] [--gpu]

Standard library only at module level (see k2lora/gpu/__init__.py).
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

MARKER = "@@K2LORA@@ "
STATUS_FILE = "status.json"
HEARTBEAT_SECONDS = 15.0

_STEP_RE = re.compile(r"(\d+)/(\d+) \[")
_LOSS_RE = re.compile(r"loss:\s*([0-9.eE+-]+)")


# ----------------------------------------------------------------------------- small helpers
def write_json(path: str, obj: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def read_json(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def gpu_info() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        return out.splitlines()[0] if out else ""
    except Exception:
        return ""


def read_total_steps(cfg_path: str) -> int:
    import yaml  # ai-toolkit depends on pyyaml

    with open(cfg_path) as f:
        conf = yaml.safe_load(f)
    return int(conf["config"]["process"][0]["train"]["steps"])


def start_streaming(cmd: list, cwd: str, log_path: str, on_line=None, echo: bool = True):
    """Start a command; a thread tees its output (including tqdm '\\r' updates) to stdout and a log file."""
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ.copy())

    def pump():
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
                    if echo:
                        print(line, flush=True)
                    log.write(raw + b"\n")
                    if on_line:
                        try:
                            on_line(line)
                        except Exception as e:  # bookkeeping must never stop the job
                            print(f"[k2lora] progress parser error: {e}", flush=True)
                log.flush()
            if buf.strip():
                log.write(buf + b"\n")

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    return proc, t


# ----------------------------------------------------------------------------- training
def run_training(cfg_path: str, run_dir: str, aitk_dir: str, python: str = "", total_steps: int = 0,
                 handle_signals: bool = False, echo: bool = True) -> dict:
    """Run `python run.py <cfg>` in the ai-toolkit folder and keep <run_dir>/status.json current.

    ai-toolkit resumes from the newest checkpoint in the training folder by itself, so running this
    again on the same run directory continues an interrupted run.
    """
    python = python or sys.executable
    total_steps = total_steps or read_total_steps(cfg_path)
    status_path = os.path.join(run_dir, STATUS_FILE)
    prev = read_json(status_path)
    now = time.time()
    status = {
        "state": "running", "step": int(prev.get("step") or 0), "start_step": None, "total": total_steps,
        "loss": None, "started": now, "updated": now, "heartbeat": now, "pid": os.getpid(),
        "attempt": int(prev.get("attempt") or 0) + 1, "gpu": gpu_info(),
    }
    lock = threading.Lock()
    stop = threading.Event()

    def flush(**updates):
        with lock:
            status.update(updates)
            status["heartbeat"] = time.time()
            write_json(status_path, status)

    flush()
    if status["gpu"]:
        print(f"[k2lora] GPU: {status['gpu']}", flush=True)
    if status["attempt"] > 1:
        print(f"[k2lora] attempt {status['attempt']}: ai-toolkit resumes from the newest checkpoint", flush=True)

    def on_line(line: str):
        m = _STEP_RE.search(line)
        if m and int(m.group(2)) == total_steps:  # the training bar, not a sampling / caching bar
            with lock:
                step = int(m.group(1))
                if status["start_step"] is None:
                    status["start_step"] = step
                status["step"] = step
                status["updated"] = time.time()
                lm = _LOSS_RE.search(line)
                if lm:
                    status["loss"] = float(lm.group(1))

    def heartbeat():
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                flush()
            except OSError as e:
                print(f"[k2lora] could not write status: {e}", flush=True)

    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    proc, pump = start_streaming([python, "run.py", cfg_path], aitk_dir, os.path.join(run_dir, "train.log"), on_line, echo)
    cancelled = threading.Event()

    if handle_signals:
        def on_signal(signum, frame):
            cancelled.set()
            print(f"[k2lora] received signal {signum}; stopping ai-toolkit", flush=True)
            proc.terminate()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, on_signal)
            except (ValueError, OSError):  # not the main thread
                pass

    rc = proc.wait()
    pump.join(timeout=30)
    stop.set()
    hb.join(timeout=5)
    state = "done" if rc == 0 else ("cancelled" if cancelled.is_set() else "failed")
    flush(state=state, returncode=rc, updated=time.time(), finished=time.time())
    return dict(status)


# ----------------------------------------------------------------------------- evaluation
def run_eval(request: dict, aitk_dir: str, python: str = "") -> dict:
    """Render prompts on Krea 2 Turbo with the LoRA (and optionally without) via ai-toolkit's inference engine.

    request = {lora_path, prompts, settings, eval_dir, job_folder?}; writes <eval_dir>/index.json.
    """
    import urllib.error
    import urllib.request

    python = python or sys.executable
    settings = request["settings"]
    prompts = list(request["prompts"])
    lora_path = request["lora_path"]
    eval_dir = request["eval_dir"]
    if not os.path.exists(lora_path):
        raise FileNotFoundError(lora_path)
    os.makedirs(eval_dir, exist_ok=True)
    job_folder = request.get("job_folder") or os.path.join(eval_dir, ".engine")
    os.makedirs(job_folder, exist_ok=True)
    endpoint = os.path.join(job_folder, "engine.json")
    if os.path.exists(endpoint):
        os.remove(endpoint)  # left over from an earlier engine; its port is gone
    engine_cfg = os.path.join(job_folder, "engine.yaml")
    with open(engine_cfg, "w") as f:
        json.dump(  # JSON is valid YAML
            {"job": "extension", "config": {"name": "k2lora_engine", "process": [
                {"type": "InferenceEngine", "device": "cuda", "engine": {"job_folder": job_folder}}]}},
            f,
        )
    proc, pump = start_streaming([python, "run.py", engine_cfg], aitk_dir, os.path.join(eval_dir, "engine.log"))
    try:
        deadline = time.time() + float(settings.get("engine_start_timeout", 1800))
        while not os.path.exists(endpoint):
            if proc.poll() is not None:
                raise RuntimeError(f"inference engine exited early with code {proc.returncode}; see eval/engine.log")
            if time.time() > deadline:
                raise TimeoutError("inference engine did not start")
            time.sleep(2)
        time.sleep(1)
        ep = read_json(endpoint)
        base = f"http://{ep.get('host', '127.0.0.1')}:{ep['port']}"
        headers = {"Content-Type": "application/json", "X-Engine-Token": ep["token"]}

        q = bool(settings.get("quantize", False))
        model = {"arch": "krea2", "name_or_path": settings["model"], "quantize": q, "quantize_te": q, "low_vram": False}
        model.update(settings.get("model_options") or {})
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
                    try:
                        info = json.loads(e.read() or b"{}")
                    except ValueError:
                        info = {}
                    info.setdefault("status", "error")
                    info.setdefault("error", f"HTTP {e.code}")
                rec = {"variant": tag, "index": i, "prompt": prompt, "seed": sample["seed"],
                       "status": info.get("status"), "error": info.get("error")}
                if info.get("status") == "done" and info.get("results"):
                    src = info["results"][0]["path"]
                    dst = os.path.join(eval_dir, f"{tag}_{i:02d}{os.path.splitext(src)[1]}")
                    shutil.copy(src, dst)
                    rec["file"] = os.path.basename(dst)
                print(f"[k2lora] eval {tag} #{i}: {rec['status']} {rec.get('error') or ''}", flush=True)
                results.append(rec)
        index = {"settings": settings, "lora": request.get("lora_label") or os.path.basename(lora_path), "results": results}
        write_json(os.path.join(eval_dir, "index.json"), index)
        return index
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        pump.join(timeout=10)


# ----------------------------------------------------------------------------- environment check
def check(aitk_dir: str, models: list, gpu: bool = False) -> dict:
    """ai-toolkit present with the krea2 arch, optional CUDA check, Hugging Face access to (gated) repos."""
    report: dict = {"aitk_dir": os.path.isdir(aitk_dir), "python": sys.version.split()[0], "models": {}}
    report["krea2_arch"] = os.path.isdir(os.path.join(aitk_dir, "extensions_built_in", "diffusion_models", "krea2"))
    try:
        with open(os.path.join(aitk_dir, "version.py")) as f:
            report["aitk_version"] = f.read().strip()
    except OSError:
        report["aitk_version"] = None
    if gpu:
        try:
            import torch

            report["torch"] = torch.__version__
            report["torch_cuda"] = torch.version.cuda
            report["cuda_available"] = bool(torch.cuda.is_available())
            if report["cuda_available"]:
                props = torch.cuda.get_device_properties(0)
                report["gpu"] = f"{props.name}, {props.total_memory / 2**30:.1f} GiB"
        except Exception as e:
            report["cuda_available"] = False
            report["torch_error"] = f"{type(e).__name__}: {e}"[:300]
        for mod in ("transformers", "bitsandbytes"):  # the local Qwen3-VL captioner needs both
            try:
                report[mod] = __import__(mod).__version__
            except Exception as e:
                report[mod] = None
                report[f"{mod}_error"] = f"{type(e).__name__}: {e}"[:200]
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)  # None: use the token from `hf auth login`
        for repo in models:
            try:
                files = [s.rfilename for s in api.model_info(repo, files_metadata=False).siblings or []]
                report["models"][repo] = {"ok": True, "safetensors": [f for f in files if f.endswith(".safetensors")][:6]}
            except Exception as e:
                report["models"][repo] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
    except ImportError as e:
        report["models"] = {repo: {"ok": False, "error": f"huggingface_hub missing: {e}"} for repo in models}
    return report


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m k2lora.gpu.aitk_runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--run-dir", required=True)
    t.add_argument("--aitk-dir", required=True)
    t.add_argument("--python", default="")
    e = sub.add_parser("eval")
    e.add_argument("--request", required=True)
    e.add_argument("--aitk-dir", required=True)
    e.add_argument("--python", default="")
    c = sub.add_parser("check")
    c.add_argument("--aitk-dir", required=True)
    c.add_argument("--model", action="append", default=[])
    c.add_argument("--gpu", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "train":
        st = run_training(args.config, args.run_dir, args.aitk_dir, args.python, handle_signals=True)
        return 0 if st["state"] == "done" else 1
    if args.cmd == "eval":
        index = run_eval(read_json(args.request), args.aitk_dir, args.python)
        print(MARKER + json.dumps({"ok": sum(r.get("status") == "done" for r in index["results"]),
                                   "total": len(index["results"])}), flush=True)
        return 0
    print(MARKER + json.dumps(check(args.aitk_dir, args.model, gpu=args.gpu)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
