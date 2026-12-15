"""Stage orchestration: prepare -> caption -> audit -> train -> fetch -> eval -> report.

Every stage records its result in <run_dir>/state.json, so `k2lora run` can be re-run
after any interruption and continues where it stopped (a remote training job keeps
running on its own and is re-attached by its saved id).
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Optional

from .audit import run_audit
from .caption import load_sample_prompts, run_captioning, training_images
from .config import PipelineConfig
from .prepare import prepare_dataset
from .state import RunState
from .train.aitk_config import build_aitk_config, dump_yaml, resolve_steps

log = logging.getLogger(__name__)


def lora_name(cfg: PipelineConfig) -> str:
    return f"{cfg.project}_krea2_lora"


class Pipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        self.state = RunState(cfg.run_dir)
        self._modal = None

    @property
    def modal(self):
        if self._modal is None:
            from .train.modal_backend import ModalBackend

            self._modal = ModalBackend(self.cfg)
        return self._modal

    # ------------------------------------------------------------------ data stages
    def prepare(self, force: bool = False) -> None:
        if self.state.done("prepare") and not force:
            log.info("prepare: already done (use --force to redo)")
            return
        entries = prepare_dataset(self.cfg)
        self.state.invalidate_from("caption")
        self.state.mark("prepare", "done", inputs=len(entries), kept=sum(e.status == "kept" for e in entries))

    def caption(self, force: bool = False, backend=None) -> None:
        if self.state.done("caption") and not force:
            log.info("caption: already done (use --force to redo; cached labels are reused)")
            return
        if backend is None and self.cfg.caption.backend == "qwen_modal":
            self.modal.deploy()  # the Qwen3-VL captioner lives in the same Modal app
        s = run_captioning(self.cfg, backend=backend)
        self.state.invalidate_from("audit")
        self.state.mark("caption", "done", trigger=s.trigger, class_word=s.class_word, total=s.total,
                        captioned=s.captioned, cached=s.cached, failed=s.failed, excluded=s.excluded)
        log.info("caption: trigger=%s class=%s | %d images, %d new, %d cached, %d failed, %d excluded",
                 s.trigger, s.class_word, s.total, s.captioned, s.cached, s.failed, s.excluded)

    def audit(self) -> list[str]:
        report, warnings = run_audit(self.cfg)
        self.state.mark("audit", "done", warnings=len(warnings))
        for w in warnings:
            log.warning("audit: %s", w)
        log.info("audit: report written to %s", self.cfg.run_dir / "audit.md")
        return warnings

    def write_aitk_config(self, run_rel: str) -> tuple[str, int]:
        prompts = load_sample_prompts(self.cfg)
        n = len(training_images(self.cfg))
        root = f"/data/{run_rel}"
        conf = build_aitk_config(
            self.cfg, name=lora_name(self.cfg), n_images=n, trigger=prompts["trigger"],
            sample_prompts=prompts["prompts"][: self.cfg.train.max_sample_prompts], dataset_path=f"{root}/dataset", training_folder=f"{root}/output",
        )
        text = dump_yaml(conf)
        (self.cfg.run_dir / "aitk_config.yaml").write_text(text, encoding="utf-8")
        return text, conf["config"]["process"][0]["train"]["steps"]

    # ------------------------------------------------------------------ remote stages
    def setup_remote(self) -> dict:
        """Deploy the Modal app and verify HF access to the gated Krea 2 repos (CPU only, cheap)."""
        self.modal.deploy()
        report = self.modal.check_setup()
        bad = [repo for repo, r in report["models"].items() if not r["ok"]]
        if not report.get("krea2_arch"):
            raise RuntimeError(f"ai-toolkit in {self.cfg.modal.aitk_image} has no krea2 arch: {report}")
        if bad:
            raise RuntimeError(
                "Hugging Face cannot access " + ", ".join(bad) + ". Accept the Krea 2 license on huggingface.co "
                f"with the account behind HF_TOKEN, and check the Modal secret '{self.cfg.modal.hf_secret}'. "
                + json.dumps({k: v for k, v in report["models"].items() if not v["ok"]})
            )
        return report

    def train(self, wait: bool = True, force: bool = False, poll_seconds: int = 60) -> None:
        tb = self.cfg.train.backend
        rem = self.state.remote
        if self.state.done("train") and not force:
            log.info("train: already done (use --force to train again)")
            return
        running = self.state.stage("train").get("status") == "running" and rem.get("train_backend") == tb
        if force or not running or not rem.get("train_id"):
            self._launch_training()
        else:
            log.info("train: re-attaching to running job %s", rem["train_id"])
        if wait:
            self.wait_training(poll_seconds)

    def _launch_training(self) -> None:
        if not self.state.done("caption"):
            raise RuntimeError("captions are missing; run `k2lora caption` first")
        n = len(training_images(self.cfg))
        run_id = time.strftime("%Y%m%d-%H%M%S")
        tb = self.cfg.train.backend
        if tb == "modal":
            run_rel = f"runs/{self.cfg.project}/{run_id}"
            text, steps = self.write_aitk_config(run_rel)
            self.setup_remote()
            self.modal.upload_run(run_rel, self.cfg.dataset_dir, text)
            call_id = self.modal.launch_training(run_rel)
            self.state.set_remote(train_backend="modal", train_id=call_id, run_rel=run_rel, run_id=run_id, steps=steps)
            log.info("train: launched on Modal (%s, %d steps, %d images). call id %s", self.cfg.train.gpu, steps, n, call_id)
        else:
            from .train.fal_backend import FalBackend

            steps = resolve_steps(self.cfg, n)
            req = FalBackend(self.cfg).launch_training(self.cfg.dataset_dir, self.cfg.run_dir, steps)
            self.state.set_remote(train_backend="fal", train_id=req, run_id=run_id, steps=steps, run_rel=None)
            log.info("train: submitted to fal (%d steps, %d images). request id %s", steps, n, req)
        self.state.invalidate_from("fetch")
        self.state.mark("train", "running", started=run_id, error=None)

    def poll_training(self) -> tuple[str, Optional[object]]:
        rem = self.state.remote
        if rem.get("train_backend") == "fal":
            from .train.fal_backend import FalBackend

            return FalBackend(self.cfg).poll(rem["train_id"])
        status, result = self.modal.poll(rem["train_id"])
        if status == "failed":
            # results expire after a while; the volume's status.json is the source of truth
            remote_status = self.modal.read_status(rem["run_rel"])
            if remote_status.get("state") == "done":
                return "done", remote_status
        return status, result

    def wait_training(self, poll_seconds: int = 60) -> None:
        rem = self.state.remote
        last = ""
        while True:
            status, result = self.poll_training()
            if status == "done":
                self.state.set_remote(train_result=result if isinstance(result, dict) else None)
                self.state.mark("train", "done")
                log.info("train: finished")
                return
            if status == "failed":
                self.state.mark("train", "failed", error=str(result))
                tail = self.modal.tail_log(rem["run_rel"], 30) if rem.get("train_backend") == "modal" else ""
                raise RuntimeError(f"training failed: {result}\n{tail}")
            line = self.progress_line()
            if line != last:
                log.info("train: %s", line)
                last = line
            time.sleep(poll_seconds)

    def progress_line(self) -> str:
        rem = self.state.remote
        if rem.get("train_backend") != "modal":
            return f"running on fal (request {rem.get('train_id')})"
        st = self.modal.read_status(rem["run_rel"])
        if not st:
            return "starting (pulling image / downloading weights on first run)"
        step, total = st.get("step") or 0, st.get("total") or rem.get("steps")
        pct = f" {100 * step / total:.0f}%" if total else ""
        eta = ""
        if step and total and st.get("started") and st.get("updated"):
            rate = (st["updated"] - st["started"]) / step
            eta = f", ~{(total - step) * rate / 60:.0f} min left"
        loss = f", loss {st['loss']:.4f}" if st.get("loss") is not None else ""
        return f"step {step}/{total}{pct}{loss}{eta} on {st.get('gpu', self.cfg.train.gpu)}"

    def cancel(self) -> None:
        rem = self.state.remote
        if not rem.get("train_id"):
            raise RuntimeError("no training job recorded")
        if rem.get("train_backend") == "fal":
            from .train.fal_backend import FalBackend

            FalBackend(self.cfg).cancel(rem["train_id"])
        else:
            self.modal.cancel(rem["train_id"])
        self.state.mark("train", "failed", error="cancelled by user")

    def fetch(self, include_checkpoints: bool = False) -> Path:
        rem = self.state.remote
        if not self.state.done("train"):
            raise RuntimeError("training has not finished")
        out = self.cfg.outputs_dir / rem["run_id"]
        if rem["train_backend"] == "modal":
            files = self.modal.download(rem["run_rel"], out, include_checkpoints=include_checkpoints)
            lora = next((f for f in files if f.name == f"{lora_name(self.cfg)}.safetensors"), None)
        else:
            from .train.fal_backend import FalBackend

            lora = FalBackend(self.cfg).download(rem["train_result"], out, lora_name(self.cfg))
        if lora is None:
            raise RuntimeError(f"final LoRA not found in {out}")
        latest = self.cfg.run_dir / f"{lora_name(self.cfg)}.safetensors"
        shutil.copy2(lora, latest)
        self.state.mark("fetch", "done", lora=str(latest), outputs=str(out))
        log.info("fetch: LoRA saved to %s", latest)
        return latest

    def evaluate(self) -> Optional[dict]:
        if not self.cfg.eval.enabled:
            log.info("eval: disabled in config")
            return None
        rem = self.state.remote
        prompts = load_sample_prompts(self.cfg)["prompts"]
        if rem["train_backend"] == "modal":
            lora_rel = self.modal.find_final_lora(rem["run_rel"], lora_name(self.cfg))
            run_rel = rem["run_rel"]
        else:  # fal-trained LoRA: push it to the volume and evaluate on Modal
            run_rel = f"runs/{self.cfg.project}/{rem['run_id']}"
            lora_rel = f"{run_rel}/{lora_name(self.cfg)}.safetensors"
            self.setup_remote()
            self.modal.upload_file(Path(self.state.stage("fetch")["lora"]), f"/{lora_rel}")
            self.state.set_remote(run_rel=run_rel)
        if not lora_rel:
            raise RuntimeError("no LoRA file found on the volume")
        log.info("eval: rendering %d prompts on %s (%d steps)%s", len(prompts), self.cfg.eval.model,
                 self.cfg.eval.steps, " + baseline" if self.cfg.eval.compare_baseline else "")
        index = self.modal.evaluate(run_rel, lora_rel, prompts)
        out = self.cfg.outputs_dir / rem["run_id"]
        self.modal.download(run_rel, out, include_checkpoints=False)
        ok = sum(r.get("status") == "done" for r in index["results"])
        self.state.mark("eval", "done", images=ok, total=len(index["results"]))
        return index

    def report(self) -> Path:
        from .report import write_report

        path = write_report(self.cfg, self.state)
        self.state.mark("report", "done", path=str(path))
        log.info("report: %s", path)
        return path

    # ------------------------------------------------------------------ all of it
    def run(self, review: bool = False, include_checkpoints: bool = False, poll_seconds: int = 60) -> None:
        self.prepare()
        self.caption()
        warnings = self.audit()
        if review and not self.state.done("train") and not self.state.remote.get("train_id"):
            log.info(
                "review: captions are in %s (*.txt) and the audit is in %s. Edit anything you like, then run "
                "`k2lora run` again (without --review) to start training.", self.cfg.dataset_dir, self.cfg.run_dir / "audit.md")
            return
        self.train(wait=True, poll_seconds=poll_seconds)
        if not self.state.done("fetch"):
            self.fetch(include_checkpoints=include_checkpoints)
        if not self.state.done("eval"):
            try:
                self.evaluate()
            except Exception as e:  # the LoRA is already safe on disk; don't fail the whole run
                log.error("eval failed: %s", e)
                self.state.mark("eval", "failed", error=str(e))
        self.report()
        if warnings:
            log.info("note: the audit raised %d warning(s); see audit.md", len(warnings))
