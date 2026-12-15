"""Train and evaluate on your own GPU with ai-toolkit (native venv or the official Docker image).

Each run gets the same layout as a downloaded Modal run, so the report reads both the same way:

  runs/<project>/outputs/<run_id>/
    dataset/          snapshot of the captioned images this run trains on
    aitk_config.yaml
    output/<name>/    ai-toolkit: final LoRA, step checkpoints, samples/
    status.json       progress, written by k2lora.gpu.aitk_runner
    train.log         ai-toolkit output;  runner.log: launcher output
    eval/             Krea 2 Turbo renders + index.json

Training runs in a detached process: closing the terminal does not stop it, `k2lora status`
shows progress, and `k2lora train` after a crash or reboot resumes from the newest checkpoint.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Iterable, Optional

from ..config import PipelineConfig
from ..gpu.aitk_runner import MARKER, read_json
from ..local_env import IS_WINDOWS, GPUInfo, LocalEnv, Mount, apply_vram_preset, gpu_for
from .aitk_config import model_options
from .modal_backend import is_checkpoint

log = logging.getLogger(__name__)

STALE_SECONDS = 120   # the runner writes a heartbeat every 15 s
RUN_MOUNT = "/data/run"
LORA_MOUNT = "/data/lora"


def _tail(path: Path, lines: int) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


class LocalBackend:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.env = LocalEnv(cfg)
        self._procs: dict[int, subprocess.Popen] = {}
        self._gpu: Optional[GPUInfo] = None
        self._gpu_checked = False

    # -------------------------------------------------------------- GPU / settings
    def gpu(self) -> Optional[GPUInfo]:
        if not self._gpu_checked:
            self._gpu, self._gpu_checked = gpu_for(self.cfg), True
        return self._gpu

    def effective_config(self) -> tuple[PipelineConfig, str]:
        """The config with the VRAM preset applied to train.* (keys you set yourself are kept)."""
        return apply_vram_preset(self.cfg, self.gpu())

    def check(self, models: list[str]) -> dict:
        """Run the environment check inside the ai-toolkit env: krea2 arch, CUDA, Hugging Face access."""
        args = ["k2lora.gpu.aitk_runner", "check", "--gpu", "--aitk-dir", self.env.aitk_ref_dir]
        for m in models:
            args += ["--model", m]
        cmd, env, cwd = self.env.command(args)
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
        for line in reversed(r.stdout.splitlines()):
            if line.startswith(MARKER):
                return json.loads(line[len(MARKER):])
        raise RuntimeError(f"environment check failed (exit code {r.returncode}):\n{(r.stderr or r.stdout)[-2000:]}")

    # -------------------------------------------------------------- run folders
    def run_root(self, run_id: str) -> Path:
        return self.cfg.outputs_dir / run_id

    def _mounts(self, run_root: Path) -> list[Mount]:
        return [Mount(run_root, RUN_MOUNT)]

    def root_ref(self, run_root: Path) -> str:
        """Where the runner sees the run folder: the host path, or the mount point in Docker."""
        return self.env.ref(run_root, self._mounts(run_root))

    def prepare_run(self, run_root: Path, dataset_dir: Path, aitk_yaml: str, fresh: bool = True) -> None:
        run_root.mkdir(parents=True, exist_ok=True)
        ds = run_root / "dataset"
        if fresh or not ds.exists():
            shutil.rmtree(ds, ignore_errors=True)
            ds.mkdir()
            for p in sorted(dataset_dir.iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    shutil.copy2(p, ds / p.name)
        (run_root / "aitk_config.yaml").write_text(aitk_yaml, encoding="utf-8")
        prev = read_json(str(run_root / "status.json"))
        # Replace any finished/failed status from an earlier attempt, so polling does not read it as this attempt's result.
        status = {"state": "starting", "step": prev.get("step", 0), "attempt": prev.get("attempt", 0),
                  "heartbeat": time.time(), "updated": time.time()}
        (run_root / "status.json").write_text(json.dumps(status, indent=2))

    # -------------------------------------------------------------- training
    def launch(self, run_root: Path, run_id: str) -> dict:
        ref = self.root_ref(run_root)
        name = f"k2lora-{self.cfg.project}-{run_id}-{int(time.time())}".lower() if self.env.docker else ""
        cmd, env, cwd = self.env.command(
            ["k2lora.gpu.aitk_runner", "train", "--config", f"{ref}/aitk_config.yaml", "--run-dir", ref,
             "--aitk-dir", self.env.aitk_ref_dir],
            self._mounts(run_root), name=name,
        )
        kwargs: dict = {}
        if IS_WINDOWS:
            # Own process group (Ctrl+C here does not reach it) and a hidden console of its own, which
            # ai-toolkit inherits, so closing this window does not stop training and no window pops up.
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True  # survives Ctrl+C and closing the terminal
        with open(run_root / "runner.log", "ab") as out:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, **kwargs)
        self._procs[proc.pid] = proc
        return {"pid": proc.pid, "container": name or None, "runner": self.cfg.local.runner}

    def is_alive(self, info: dict) -> bool:
        pid = info.get("pid")
        if not pid:
            return False
        proc = self._procs.get(pid)
        if proc is not None:  # started by this process: exact answer, and reaps the zombie
            return proc.poll() is None
        return _pid_is_runner(int(pid))

    def poll(self, run_root: Path, info: dict) -> tuple[str, Optional[object]]:
        """('running', None) | ('done', status) | ('failed', message)."""
        st = read_json(str(run_root / "status.json"))
        state = st.get("state")
        if state == "done":
            return "done", st
        if state in ("failed", "cancelled"):
            return "failed", (f"ai-toolkit {state} (exit code {st.get('returncode')}); see {run_root / 'train.log'}\n"
                              + _tail(run_root / "train.log", 25))
        alive = self.is_alive(info)
        own_and_dead = info.get("pid") in self._procs and not alive
        if state == "running":
            if alive or (not own_and_dead and time.time() - float(st.get("heartbeat", 0)) < STALE_SECONDS):
                return "running", None
            return "failed", ("the training process stopped without finishing (reboot, out-of-memory kill, or killed "
                              "by hand?). Run `k2lora train` to resume from the newest checkpoint.")
        if alive:
            return "running", None  # starting: pulling the image / loading
        return "failed", "the runner exited before training started:\n" + _tail(run_root / "runner.log", 25)

    def cancel(self, info: dict) -> None:
        if info.get("container") and shutil.which("docker"):
            subprocess.run(["docker", "stop", "-t", "60", info["container"]], capture_output=True)
        pid = info.get("pid")
        if pid and self.is_alive(info):
            if IS_WINDOWS:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            else:
                try:
                    os.killpg(int(pid), signal.SIGTERM)  # the runner and ai-toolkit share its process group
                except ProcessLookupError:
                    pass

    # -------------------------------------------------------------- progress / results
    def read_status(self, run_rel: str) -> dict:
        return read_json(str(Path(run_rel) / "status.json"))

    def tail_log(self, run_rel: str, lines: int = 20) -> str:
        return _tail(Path(run_rel) / "train.log", lines)

    def find_final_lora(self, run_root: Path, name: str) -> Optional[Path]:
        out = run_root / "output" / name
        final = out / f"{name}.safetensors"
        if final.exists():
            return final
        ckpts = sorted(p for p in out.glob("*.safetensors") if is_checkpoint(p.name))
        return ckpts[-1] if ckpts else None

    # -------------------------------------------------------------- evaluation
    def evaluate(self, lora: Path, prompts: Iterable[str], out_root: Path, eff_cfg: PipelineConfig) -> dict:
        """Render the prompts on Krea 2 Turbo with / without the LoRA; blocks until done."""
        e = self.cfg.eval
        eval_dir = out_root / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        lora = lora.resolve()
        mounts = [Mount(out_root, RUN_MOUNT), Mount(lora.parent, LORA_MOUNT, read_only=True)]
        ref = lambda p: self.env.ref(p, mounts)  # noqa: E731
        settings = {
            "model": e.model, "steps": e.steps, "guidance": e.guidance, "width": e.width, "height": e.height,
            "seed": e.seed, "lora_strength": e.lora_strength, "compare_baseline": e.compare_baseline,
            "model_options": model_options(eff_cfg.train),
        }
        request = {"lora_path": ref(lora), "lora_label": lora.name, "prompts": list(prompts), "settings": settings,
                   "eval_dir": ref(eval_dir), "job_folder": ref(eval_dir / ".engine")}
        req_path = eval_dir / "request.json"
        req_path.write_text(json.dumps(request, indent=2))
        name = f"k2lora-eval-{os.getpid()}" if self.env.docker else ""
        cmd, env, cwd = self.env.command(
            ["k2lora.gpu.aitk_runner", "eval", "--request", ref(req_path), "--aitk-dir", self.env.aitk_ref_dir],
            mounts, name=name,
        )
        rc = subprocess.run(cmd, cwd=cwd, env=env).returncode
        if rc != 0:
            raise RuntimeError(f"evaluation failed (exit code {rc}); see {eval_dir / 'engine.log'}")
        return json.loads((eval_dir / "index.json").read_text())


def _pid_is_runner(pid: int) -> bool:
    """Is `pid` still our runner (or the docker client running it)? Guards against reused pids."""
    if IS_WINDOWS:
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return str(pid) in r.stdout
    cmdline = Path(f"/proc/{pid}/cmdline")
    if cmdline.parent.exists():
        try:
            return b"aitk_runner" in cmdline.read_bytes()
        except OSError:
            return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False
