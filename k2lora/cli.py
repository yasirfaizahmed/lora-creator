"""k2lora command line.

  k2lora init ./my_images --project mira --name "Mira"     # write k2lora.yaml
  k2lora setup-local                                       # install ai-toolkit for local GPU runs (optional)
  k2lora doctor [--remote] [--local]                       # check credentials, cloud and local GPU setup
  k2lora run [--review]                                    # everything, resumable
  k2lora prepare | caption | audit | train | status | fetch | eval | report | cancel | deploy
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .config import PipelineConfig, default_config_yaml, derive_trigger, load_config


class ConfigMissing(SystemExit):
    pass


def _config(args) -> PipelineConfig:
    path = Path(args.config)
    if not path.exists():
        print(f"config file not found: {path.resolve()}\n"
              "  create one with `k2lora init <your_images_folder> --name \"Name\"`, or copy configs/local.yaml "
              "to k2lora.yaml (everything on your GPU), or pass -c <file>", file=sys.stderr)
        raise ConfigMissing(2)
    return load_config(path)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpx2", "httpcore", "anthropic", "hpack", "grpclib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def cmd_init(args) -> int:
    out = Path(args.output)
    if out.exists() and not args.force:
        print(f"{out} already exists (use --force to overwrite)", file=sys.stderr)
        return 1
    project = args.project or Path(args.input_dir).resolve().name
    trigger = args.trigger or (derive_trigger(args.name, project) if args.name else "")
    out.write_text(default_config_yaml(project, args.input_dir, trigger, args.name or ""), encoding="utf-8")
    print(f"wrote {out}. Next: `k2lora doctor`, then `k2lora run --review`.")
    return 0


def cmd_doctor(args) -> int:
    cfg = _config(args)
    ok = True

    def line(good: bool, what: str, fix: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"  [{'ok' if good else '!!'}] {what}" + ("" if good else f"\n       -> {fix}"))

    print(f"config: {args.config}  (project {cfg.project}, input {cfg.input_path})")
    line(cfg.input_path.is_dir(), f"input_dir exists: {cfg.input_path}", "point input_dir at your folder of images")
    if cfg.caption.backend == "claude":
        has_cred = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")) or (
            Path.home() / ".config" / "anthropic").exists()
        line(_importable("anthropic"), "anthropic SDK installed", "pip install 'k2lora[claude]'")
        line(has_cred, "Anthropic credentials", "run `ant auth login`, or export ANTHROPIC_API_KEY")
    uses_local = (cfg.train.backend == "local" or cfg.caption.backend == "local"
                  or (cfg.eval.enabled and cfg.eval_backend == "local"))
    needs_modal = (cfg.train.backend == "modal" or cfg.caption.backend == "qwen_modal"
                   or (cfg.eval.enabled and cfg.eval_backend == "modal"))
    if uses_local:
        _doctor_local(cfg, line)
    if needs_modal:
        line(_importable("modal"), "modal SDK installed", "pip install 'k2lora[modal]'")
        has_tok = bool(os.environ.get("MODAL_TOKEN_ID")) or (Path.home() / ".modal.toml").exists()
        line(has_tok, "Modal token", "run `modal token new`")
        print(f"  [..] Modal secret '{cfg.modal.hf_secret}' with HF_TOKEN must exist "
              f"(`modal secret create {cfg.modal.hf_secret} HF_TOKEN=hf_...`); checked with --remote")
    if cfg.train.backend == "fal":
        line(_importable("fal_client"), "fal-client installed", "pip install 'k2lora[fal]'")
        line(bool(os.environ.get("FAL_KEY")), "FAL_KEY set", "export FAL_KEY=... (fal.ai dashboard)")
    if args.local and uses_local and ok:
        from .runner import Pipeline

        print("checking the ai-toolkit environment on your GPU (imports torch, asks Hugging Face)...")
        report = Pipeline(cfg).setup_local()
        print(f"  [ok] ai-toolkit {report.get('aitk_version')} with krea2 arch, python {report.get('python')}")
        print(f"  [ok] torch {report.get('torch')} (CUDA {report.get('torch_cuda')}) sees {report.get('gpu')}")
        if cfg.caption.backend == "local":
            print(f"  [{'ok' if report.get('transformers') else '!!'}] transformers {report.get('transformers')}, "
                  f"bitsandbytes {report.get('bitsandbytes')}")
        for repo, r in report["models"].items():
            print(f"  [ok] HF access: {repo}")
    if args.remote and needs_modal and ok:
        from .runner import Pipeline

        print("deploying Modal app and checking Hugging Face access (CPU only)...")
        report = Pipeline(cfg).setup_remote()
        print(f"  [ok] ai-toolkit image: {report.get('aitk_version')} with krea2 arch")
        for repo, r in report["models"].items():
            print(f"  [ok] HF access: {repo} ({', '.join(r.get('safetensors', [])) or 'no safetensors listed'})")
    print("all good" if ok else "fix the items marked !! above")
    return 0 if ok else 1


def _doctor_local(cfg, line) -> None:
    from .local_env import MIN_DRIVER_CU130, LocalEnv, apply_vram_preset, gpu_for, vlm_quantization

    env = LocalEnv(cfg)
    gpu = gpu_for(cfg)
    line(gpu is not None, f"NVIDIA GPU {cfg.local.gpu_index}: {gpu.name + f', {gpu.total_gib:.0f} GB' if gpu else 'not found'}",
         "install the NVIDIA driver so that `nvidia-smi` works (local runs need an NVIDIA GPU)")
    if gpu:
        line(gpu.driver_major >= MIN_DRIVER_CU130, f"driver {gpu.driver} (CUDA 13 wheels need >= {MIN_DRIVER_CU130})",
             f"update the NVIDIA driver to {MIN_DRIVER_CU130} or newer")
        if cfg.train.backend == "local":
            try:
                eff, preset = apply_vram_preset(cfg, gpu)
                t = eff.train
                q = f"{t.qtype} (transformer)" if t.quantize else "off"
                print(f"  [ok] training memory preset '{preset}': quantize={q}, low_vram={t.low_vram}, "
                      f"cache_text_embeddings={t.cache_text_embeddings}, layer_offloading={t.layer_offloading}, "
                      f"resolutions={t.resolutions}")
            except RuntimeError as e:
                line(False, "enough VRAM to train Krea 2", str(e))
        if cfg.caption.backend == "local":
            q = vlm_quantization(cfg.caption.local_quantize, gpu)
            print(f"  [ok] captioner {cfg.caption.qwen_model} in {'bf16' if q == 'none' else q}")
    problems = env.problems()
    for what, fix in problems:
        line(False, what, fix)
    if not problems:
        where = f"image {cfg.local.docker_image}" if env.docker else f"{env.aitk_dir} with {env.python}"
        print(f"  [ok] ai-toolkit runner: {cfg.local.runner} ({where})")
    has_hf = bool(os.environ.get("HF_TOKEN")) or (env.hf_home / "token").exists()
    line(has_hf, "Hugging Face token (for the gated Krea 2 weights)",
         "accept the license on huggingface.co/krea/Krea-2-Raw (and -Turbo), then `hf auth login` or export HF_TOKEN")
    print("  [..] `k2lora doctor --local` also imports torch in that environment and checks Hugging Face access")


def cmd_setup_local(args) -> int:
    from .local_env import MIN_DRIVER_CU130, LocalEnv, detect_gpus, setup_steps

    if Path(args.config).exists():
        cfg = load_config(args.config)
    else:  # installing ai-toolkit does not need a project yet: use the default `local:` settings
        cfg = PipelineConfig(project="setup", input_dir=".")
        cfg.base_dir = Path.cwd()
    env = LocalEnv(cfg)
    print(f"runner: {cfg.local.runner}, ai-toolkit: " + (cfg.local.docker_image if env.docker else str(env.aitk_dir))
          + ("" if Path(args.config).exists() else f"  (defaults; {args.config} not found)"))
    gpus = detect_gpus()
    if not gpus:
        print("warning: nvidia-smi found no NVIDIA GPU; local training and captioning need one", file=sys.stderr)
    for g in gpus:
        note = "" if g.driver_major >= MIN_DRIVER_CU130 else f"  <- driver {MIN_DRIVER_CU130}+ needed for CUDA 13 wheels"
        print(f"found {g}{note}")
    steps = setup_steps(cfg, args.python)
    if not steps:
        print("nothing to install: local.python is set, so k2lora uses that environment as it is")
    for desc, cmd, cwd in steps:
        print(f"==> {desc}\n    {shlex.join(cmd)}" + (f"    (in {cwd})" if cwd else ""), flush=True)
        if not args.dry_run:
            r = subprocess.run(cmd, cwd=cwd)
            if r.returncode != 0:
                print(f"step failed with exit code {r.returncode}: {desc}", file=sys.stderr)
                return r.returncode
    if args.dry_run:
        return 0
    hf = "hf" if env.docker else str(env.venv_python.parent / "hf")
    print(
        "\nnext:\n"
        "  1. accept the Krea 2 license on https://huggingface.co/krea/Krea-2-Raw and https://huggingface.co/krea/Krea-2-Turbo\n"
        f"  2. log in once: `{hf} auth login`  (or put HF_TOKEN=hf_... in .env)\n"
        "  3. `k2lora doctor --local`")
    return 0


def _importable(mod: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(mod) is not None


def cmd_status(args) -> int:
    from .runner import Pipeline

    cfg = _config(args)
    p = Pipeline(cfg)
    print(f"run dir: {cfg.run_dir}")
    for name in ("prepare", "caption", "audit", "train", "fetch", "eval", "report"):
        st = p.state.stage(name)
        extra = {k: v for k, v in st.items() if k not in ("status", "updated_at") and v is not None}
        print(f"  {name:8s} {st.get('status', '-'):8s} {extra if extra else ''}")
    rem = p.state.remote
    if rem.get("train_id") and p.state.stage("train").get("status") == "running":
        status, result = p.poll_training()
        print(f"remote job: {rem['train_backend']} {rem['train_id']} -> {status}")
        if status == "running":
            print("  " + p.progress_line())
        elif status == "failed":
            print(f"  error: {result}")
        src = p._status_source()
        if src is not None and args.log:
            print(src.tail_log(rem["run_rel"], args.log))
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_env()
    ap = argparse.ArgumentParser(prog="k2lora", description="Krea 2 character LoRA pipeline (train on Raw, run on Turbo).")
    ap.add_argument("-c", "--config", default="k2lora.yaml", help="pipeline config (default: k2lora.yaml)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="write a starter config")
    s.add_argument("input_dir")
    s.add_argument("--project")
    s.add_argument("--name", help="character name (also used to derive the trigger)")
    s.add_argument("--trigger")
    s.add_argument("-o", "--output", default="k2lora.yaml")
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("doctor", help="check credentials and GPU setup")
    s.add_argument("--remote", action="store_true", help="also deploy to Modal and check HF access there (CPU only)")
    s.add_argument("--local", action="store_true", help="also check torch/CUDA and HF access in the local ai-toolkit env")

    s = sub.add_parser("setup-local", help="install ai-toolkit for local GPU runs (git clone + venv, or docker pull)")
    s.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    s.add_argument("--python", default="", help="interpreter for the new venv (default: this one; 3.12 recommended)")

    for name, hlp in (("prepare", "clean / dedupe / resize the images"), ("caption", "auto-label the dataset")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--force", action="store_true")
    sub.add_parser("audit", help="dataset balance report -> audit.md")

    s = sub.add_parser("train", help="launch training, re-attach to it, or resume it after a crash")
    s.add_argument("--no-wait", action="store_true", help="launch and return; check later with `k2lora status`")
    s.add_argument("--force", action="store_true", help="start a new training run even if one finished")
    s.add_argument("--poll", type=int, default=60)

    s = sub.add_parser("status", help="stage table + live training progress")
    s.add_argument("--log", type=int, default=0, help="also print the last N lines of train.log")

    sub.add_parser("cancel", help="stop the training job (Modal, local or fal)")
    s = sub.add_parser("fetch", help="download the LoRA, samples and logs")
    s.add_argument("--checkpoints", action="store_true", help="also download every intermediate checkpoint")
    sub.add_parser("eval", help="render test prompts on Krea 2 Turbo with/without the LoRA")
    sub.add_parser("report", help="write report.html")
    sub.add_parser("deploy", help="deploy the Modal app (done automatically before training)")

    s = sub.add_parser("run", help="run every stage; safe to re-run after an interruption")
    s.add_argument("--review", action="store_true", help="stop after captioning so you can edit captions")
    s.add_argument("--checkpoints", action="store_true")
    s.add_argument("--poll", type=int, default=60)

    args = ap.parse_args(argv)
    _setup_logging(args.verbose)

    if args.cmd == "init":
        return cmd_init(args)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "setup-local":
        return cmd_setup_local(args)

    from .runner import Pipeline

    cfg = _config(args)
    p = Pipeline(cfg)
    try:
        if args.cmd == "prepare":
            p.prepare(force=args.force)
        elif args.cmd == "caption":
            p.caption(force=args.force)
        elif args.cmd == "audit":
            p.audit()
        elif args.cmd == "train":
            p.train(wait=not args.no_wait, force=args.force, poll_seconds=args.poll)
        elif args.cmd == "cancel":
            p.cancel()
        elif args.cmd == "fetch":
            p.fetch(include_checkpoints=args.checkpoints)
        elif args.cmd == "eval":
            p.evaluate()
        elif args.cmd == "report":
            p.report()
        elif args.cmd == "deploy":
            p.modal.deploy()
        elif args.cmd == "run":
            p.run(review=args.review, include_checkpoints=args.checkpoints, poll_seconds=args.poll)
    except KeyboardInterrupt:
        print("\ninterrupted. A started training job keeps running in the background (Modal or local); "
              "re-run the same command to re-attach, or check `k2lora status`.")
        return 130
    except Exception as e:
        logging.getLogger("k2lora").error("%s", e, exc_info=args.verbose)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
