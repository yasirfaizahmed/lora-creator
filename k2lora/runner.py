"""Stage orchestration: prepare -> caption -> audit -> train -> fetch -> eval -> report.

Every stage records its result in <run_dir>/state.json, so `k2lora run` can be re-run
after any interruption and continues where it stopped. A training job (Modal or a detached
local process) keeps running on its own and is re-attached by its saved id; one that died
part-way is resumed from its newest checkpoint.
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

RESUMABLE = ("modal", "local")  # ai-toolkit resumes from the newest checkpoint in the run folder


def lora_name(cfg: PipelineConfig) -> str:
    return f"{cfg.project}_krea2_lora"


class Pipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        self.state = RunState(cfg.run_dir)
        self._modal = None
        self._local = None

    @property
    def modal(self):
        if self._modal is None:
            from .train.modal_backend import ModalBackend

            self._modal = ModalBackend(self.cfg)
        return self._modal

    @property
    def local(self):
        if self._local is None:
            from .train.local_backend import LocalBackend

            self._local = LocalBackend(self.cfg)
        return self._local

    def _status_source(self):
        """The backend whose read_status / tail_log describe the current training run (None for fal)."""
        tb = self.state.remote.get("train_backend")
        return self.modal if tb == "modal" else self.local if tb == "local" else None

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
        if backend is None and self.cfg.caption.backend == "local":
            problems = self.local.env.problems()
            if problems:
                raise RuntimeError("local captioning: " + "; ".join(f"{what} -> {fix}" for what, fix in problems))
        s = run_captioning(self.cfg, backend=backend)
        self.state.invalidate_from("audit")
        self.state.mark("caption", "done", trigger=s.trigger, class_word=s.class_word, total=s.total,
                        captioned=s.captioned, cached=s.cached, failed=s.failed, excluded=s.excluded,
                        flagged=s.lint_flagged)
        log.info("caption: trigger=%s class=%s | %d images, %d new, %d cached, %d failed, %d excluded, %d flagged for review",
                 s.trigger, s.class_word, s.total, s.captioned, s.cached, s.failed, s.excluded, s.lint_flagged)

    def audit(self) -> list[str]:
        report, warnings = run_audit(self.cfg)
        self.state.mark("audit", "done", warnings=len(warnings))
        for w in warnings:
            log.warning("audit: %s", w)
        log.info("audit: report written to %s", self.cfg.run_dir / "audit.md")
        return warnings

    def write_aitk_config(self, root: str, cfg: Optional[PipelineConfig] = None) -> tuple[str, int]:
        """ai-toolkit job config for a run folder at `root` (as the trainer sees it)."""
        cfg = cfg or self.cfg
        prompts = load_sample_prompts(self.cfg)
        n = len(training_images(self.cfg))
        conf = build_aitk_config(
            cfg, name=lora_name(self.cfg), n_images=n, trigger=prompts["trigger"],
            sample_prompts=prompts["prompts"][: cfg.train.max_sample_prompts], dataset_path=f"{root}/dataset",
            training_folder=f"{root}/output",
        )
        text = dump_yaml(conf)
        (self.cfg.run_dir / "aitk_config.yaml").write_text(text, encoding="utf-8")
        return text, conf["config"]["process"][0]["train"]["steps"]

    # ------------------------------------------------------------------ training stages
    def _eval_models(self) -> list[str]:
        models = [self.cfg.train.base_model]
        if self.cfg.eval.enabled:
            models.append(self.cfg.eval.model)
        return models

    def setup_local(self) -> dict:
        """Check the local ai-toolkit environment: krea2 arch, CUDA, Hugging Face access (a few seconds)."""
        problems = self.local.env.problems()
        if problems:
            raise RuntimeError("local GPU setup: " + "; ".join(f"{what} -> {fix}" for what, fix in problems))
        report = self.local.check(self._eval_models())
        if not report.get("krea2_arch"):
            raise RuntimeError(f"ai-toolkit at {self.local.env.aitk_ref_dir} has no krea2 arch (version "
                               f"{report.get('aitk_version')}); run `k2lora setup-local` or update ai-toolkit")
        if not report.get("cuda_available"):
            raise RuntimeError(
                f"PyTorch in the ai-toolkit environment cannot use a CUDA GPU ({report.get('torch_error') or report.get('torch')}, "
                f"CUDA {report.get('torch_cuda')}). ai-toolkit's torch 2.13 cu130 wheels need NVIDIA driver >= 580.")
        bad = {k: v for k, v in report["models"].items() if not v["ok"]}
        if bad:
            raise RuntimeError(
                "Hugging Face cannot access " + ", ".join(bad) + ". Accept the Krea 2 license on huggingface.co, then "
                "run `hf auth login` (or export HF_TOKEN) with that account. " + json.dumps(bad))
        return report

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
        status = self.state.stage("train").get("status")
        same_job = rem.get("train_backend") == tb and rem.get("train_id")
        if force or not same_job or status not in ("running", "failed"):
            self._launch_training()
        elif status == "running":
            state, result = self.poll_training()
            if state == "failed" and tb in RESUMABLE:
                log.warning("train: the previous job stopped (%s); resuming it", str(result).splitlines()[0])
                self._launch_training(resume=True)
            else:
                log.info("train: re-attaching to running job %s", rem["train_id"])
        elif tb in RESUMABLE:
            log.info("train: resuming run %s from its newest checkpoint (use --force for a fresh run)", rem.get("run_id"))
            self._launch_training(resume=True)
        else:
            self._launch_training()
        if wait:
            self.wait_training(poll_seconds)

    def _launch_training(self, resume: bool = False) -> None:
        if not self.state.done("caption"):
            raise RuntimeError("captions are missing; run `k2lora caption` first")
        n = len(training_images(self.cfg))
        rem = self.state.remote
        run_id = rem["run_id"] if resume else time.strftime("%Y%m%d-%H%M%S")
        tb = self.cfg.train.backend
        if tb == "modal":
            run_rel = rem["run_rel"] if resume else f"runs/{self.cfg.project}/{run_id}"
            text, steps = self.write_aitk_config(f"/data/{run_rel}")
            self.setup_remote()
            self.modal.upload_run(run_rel, self.cfg.dataset_dir, text, include_dataset=not resume)
            call_id = self.modal.launch_training(run_rel)
            self.state.set_remote(train_backend="modal", train_id=call_id, run_rel=run_rel, run_id=run_id, steps=steps)
            log.info("train: %s on Modal (%s, %d steps, %d images). call id %s", "resumed" if resume else "launched",
                     self.cfg.train.gpu, steps, n, call_id)
        elif tb == "local":
            lb = self.local
            eff, preset = lb.effective_config()
            if not resume:
                base, k = run_id, 1
                while lb.run_root(run_id).exists():  # never train a fresh run into an old run's folder
                    k += 1
                    run_id = f"{base}-{k}"
            run_root = lb.run_root(run_id)
            text, steps = self.write_aitk_config(lb.root_ref(run_root), cfg=eff)
            self.setup_local()
            lb.prepare_run(run_root, self.cfg.dataset_dir, text, fresh=not resume)
            info = lb.launch(run_root, run_id)
            self.state.set_remote(train_backend="local", train_id=f"local-{info['pid']}", run_rel=str(run_root),
                                  run_id=run_id, steps=steps, local=info, vram_preset=preset)
            t = eff.train
            log.info("train: %s on %s (%s, preset %s: quantize=%s, cache_text_embeddings=%s, layer_offloading=%s, "
                     "resolutions=%s), %d steps, %d images. Logs: %s", "resumed" if resume else "started",
                     lb.gpu() or f"GPU {self.cfg.local.gpu_index}", self.cfg.local.runner, preset,
                     t.qtype if t.quantize else False,
                     t.cache_text_embeddings, t.layer_offloading, t.resolutions, steps, n, run_root / "train.log")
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
        if rem.get("train_backend") == "local":
            return self.local.poll(Path(rem["run_rel"]), rem.get("local") or {})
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
                src = self._status_source()
                tail = src.tail_log(rem["run_rel"], 30) if src and rem.get("train_backend") == "modal" else ""
                hint = " Run `k2lora train` to resume from the newest checkpoint." if rem.get("train_backend") in RESUMABLE else ""
                raise RuntimeError(f"training failed: {result}\n{tail}{hint}".rstrip())
            line = self.progress_line()
            if line != last:
                log.info("train: %s", line)
                last = line
            time.sleep(poll_seconds)

    def progress_line(self) -> str:
        rem = self.state.remote
        src = self._status_source()
        if src is None:
            return f"running on fal (request {rem.get('train_id')})"
        st = src.read_status(rem["run_rel"])
        if not st or st.get("state") == "starting" or st.get("start_step") is None:
            return "starting (pulling the image / downloading weights / caching latents on the first run)"
        step, total = st.get("step") or 0, st.get("total") or rem.get("steps")
        pct = f" {100 * step / total:.0f}%" if total else ""
        eta = ""
        done_here = step - (st.get("start_step") or 0)
        if done_here > 0 and total and st.get("started") and st.get("updated"):
            rate = (st["updated"] - st["started"]) / done_here
            eta = f", ~{(total - step) * rate / 60:.0f} min left"
        loss = f", loss {st['loss']:.4f}" if st.get("loss") is not None else ""
        where = st.get("gpu") or (self.cfg.train.gpu if rem.get("train_backend") == "modal" else "local GPU")
        return f"step {step}/{total}{pct}{loss}{eta} on {where}"

    def cancel(self) -> None:
        rem = self.state.remote
        if not rem.get("train_id"):
            raise RuntimeError("no training job recorded")
        if rem.get("train_backend") == "fal":
            from .train.fal_backend import FalBackend

            FalBackend(self.cfg).cancel(rem["train_id"])
        elif rem.get("train_backend") == "local":
            self.local.cancel(rem.get("local") or {})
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
        elif rem["train_backend"] == "local":
            out = Path(rem["run_rel"])  # already on disk, checkpoints included
            lora = self.local.find_final_lora(out, lora_name(self.cfg))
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
        if not rem.get("run_id"):
            raise RuntimeError("nothing to evaluate yet; train first")
        out = self.cfg.outputs_dir / rem["run_id"]
        needs_local_copy = self.cfg.eval_backend == "local" or rem.get("train_backend") != "modal"
        if needs_local_copy and not self.state.done("fetch"):
            raise RuntimeError("the LoRA has not been fetched yet; run `k2lora fetch` first")
        if self.cfg.eval_backend == "local":
            lora = Path(self.state.stage("fetch")["lora"])
            eff, preset = self.local.effective_config()
            log.info("eval: rendering %d prompts on %s locally (%d steps, preset %s)%s", len(prompts), self.cfg.eval.model,
                     self.cfg.eval.steps, preset, " + baseline" if self.cfg.eval.compare_baseline else "")
            index = self.local.evaluate(lora, prompts, out, eff)
            ok = sum(r.get("status") == "done" for r in index["results"])
            self.state.mark("eval", "done", images=ok, total=len(index["results"]))
            return index
        if rem["train_backend"] == "modal":
            lora_rel = self.modal.find_final_lora(rem["run_rel"], lora_name(self.cfg))
            run_rel = rem["run_rel"]
        else:  # trained on fal or locally: push the LoRA to the volume and evaluate on Modal
            run_rel = f"runs/{self.cfg.project}/{rem['run_id']}"
            lora_rel = f"{run_rel}/{lora_name(self.cfg)}.safetensors"
            self.setup_remote()
            self.modal.upload_file(Path(self.state.stage("fetch")["lora"]), f"/{lora_rel}")
        if not lora_rel:
            raise RuntimeError("no LoRA file found on the volume")
        log.info("eval: rendering %d prompts on %s (%d steps)%s", len(prompts), self.cfg.eval.model,
                 self.cfg.eval.steps, " + baseline" if self.cfg.eval.compare_baseline else "")
        index = self.modal.evaluate(run_rel, lora_rel, prompts)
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
