"""Local GPU mode: VRAM presets, the Docker command, and a full `k2lora run` against a fake ai-toolkit.

The fake ai-toolkit (tests/fake_aitk.py) runs as a real subprocess through the real runner
(k2lora.gpu.aitk_runner), launched detached exactly as on a GPU machine, from the copied runtime.
"""

from __future__ import annotations

import json
import os
import sys

import pytest
import yaml

import k2lora.train.local_backend as local_backend_mod
from k2lora.config import PipelineConfig
from k2lora.gpu import aitk_runner
from k2lora.local_env import (GPUInfo, LocalEnv, Mount, apply_vram_preset, preset_for_vram, setup_steps,
                              vlm_quantization)
from k2lora.runner import Pipeline, lora_name
from k2lora.train.aitk_config import model_options

from .conftest import FakeBackend
from .fake_aitk import make_fake_aitk

RTX4090 = GPUInfo(0, "NVIDIA GeForce RTX 4090", 23.99, "580.95.05")
RTX3060 = GPUInfo(0, "NVIDIA GeForce RTX 3060", 11.99, "580.95.05")


# ----------------------------------------------------------------------------- presets
@pytest.mark.parametrize("gib,name", [(80, "80gb"), (48, "48gb"), (32, "32gb"), (24, "24gb"), (23.99, "24gb"),
                                      (16, "16gb"), (11.99, "12gb"), (10.75, None)])
def test_preset_for_vram(gib, name):
    assert preset_for_vram(gib) == name


def test_apply_preset_keeps_explicit_settings(tmp_path):
    cfg = PipelineConfig(project="p", input_dir=".", train={"backend": "local", "quantize": False})
    eff, name = apply_vram_preset(cfg, RTX4090)
    assert name == "24gb"
    assert eff.train.quantize is False  # you set it, the preset does not override it
    assert eff.train.low_vram is True and eff.train.cache_text_embeddings is True
    assert cfg.train.cache_text_embeddings is False  # original untouched

    small = PipelineConfig(project="p", input_dir=".", train={"backend": "local"})
    eff16, _ = apply_vram_preset(small, GPUInfo(0, "RTX 4060 Ti", 16, "580.1"))
    assert eff16.train.qtype == "uint4" and eff16.train.resolutions == [512, 768, 1024]

    eff12, name12 = apply_vram_preset(small, GPUInfo(0, "RTX 3060", 11.99, "580.1"))
    assert name12 == "12gb" and eff12.train.resolutions == [512, 768] and not eff12.train.layer_offloading
    opts = model_options(eff12.train)
    assert opts["quantize"] and opts["quantize_te"] and opts["low_vram"] and opts["qtype"] == "uint4"
    assert "layer_offloading" not in opts
    assert "qtype" not in model_options(apply_vram_preset(small, RTX4090)[0].train)  # 8-bit default

    offload = small.model_copy(update={"train": small.train.model_copy(update={"layer_offloading": True})})
    assert model_options(offload.train)["layer_offloading"] is True

    with pytest.raises(RuntimeError, match="11 GB"):
        apply_vram_preset(small, GPUInfo(0, "RTX 2080 Ti", 10.75, "580.1"))
    none = small.model_copy(update={"local": small.local.model_copy(update={"vram_preset": "none"})})
    assert apply_vram_preset(none, None)[0] is none


def test_vlm_quantization():
    assert vlm_quantization("auto", RTX4090) == "none"
    assert vlm_quantization("auto", RTX3060) == "4bit"
    assert vlm_quantization("8bit", None) == "8bit"
    with pytest.raises(RuntimeError):
        vlm_quantization("auto", None)


# ----------------------------------------------------------------------------- docker / native commands
def test_docker_command(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    cfg.local.runner = "docker"
    cfg.local.hf_home = str(tmp_path / "hf")
    cfg.local.gpu_index = 1
    env = LocalEnv(cfg)
    run_root = tmp_path / "runs" / "x"
    run_root.mkdir(parents=True)
    mounts = [Mount(run_root, "/data/run")]
    assert env.ref(run_root / "aitk_config.yaml", mounts) == "/data/run/aitk_config.yaml"
    cmd, _, cwd = env.command(["k2lora.gpu.aitk_runner", "train"], mounts, name="k2lora-test")
    joined = " ".join(cmd)
    assert cmd[:2] == ["docker", "run"] and cwd is None
    assert "--gpus device=1" in joined and "--name k2lora-test" in joined and "--init" in cmd
    assert f"{tmp_path / 'hf'}:/cache/hf" in joined and f"{run_root}:/data/run" in joined
    assert "/opt/k2lora:ro" in joined and "PYTHONPATH=/opt/k2lora" in joined
    assert "hf_secret_value" not in joined  # passed by name, never on the command line
    i = cmd.index("HF_TOKEN")
    assert cmd[i - 1] == "-e"
    assert cmd[-4:] == ["python", "-m", "k2lora.gpu.aitk_runner", "train"]
    assert cmd[cmd.index("python") - 1] == "ostris/aitoolkit:0.14.2"
    assert [s[0] for s in setup_steps(cfg)] == ["pull the ai-toolkit image"]


def test_native_command_and_runtime(cfg, tmp_path):
    cfg.local.aitk_dir = str(tmp_path / "aitk")
    env = LocalEnv(cfg)
    cmd, e, cwd = env.command(["k2lora.gpu.vlm", "--serve"])
    assert cmd[0] == str(env.venv_python) and cwd == str(tmp_path / "aitk")
    assert env.venv_python.parent.name in ("bin", "Scripts")
    runtime = e["PYTHONPATH"].split(os.pathsep)[0]
    assert sorted(p.name for p in (tmp_path / "runs" / "mira" / ".k2lora_runtime").rglob("*.py")) == \
        ["__init__.py", "__init__.py", "aitk_runner.py", "vlm.py"]
    assert runtime.startswith(str(cfg.run_dir / ".k2lora_runtime"))
    assert e["CUDA_VISIBLE_DEVICES"] == "0"
    names = [s[0] for s in setup_steps(cfg)]
    assert names[0] == "clone ai-toolkit" and names[-1] == "install ai-toolkit requirements"


# ----------------------------------------------------------------------------- runner
def test_aitk_runner_check(tmp_path):
    aitk = make_fake_aitk(tmp_path / "aitk")
    rep = aitk_runner.check(str(aitk), [])
    assert rep["krea2_arch"] and "0.14.2" in rep["aitk_version"]


# ----------------------------------------------------------------------------- full local pipeline
@pytest.fixture
def local_pipeline(cfg, tmp_path, monkeypatch):
    import k2lora.runner as runner_mod

    aitk = make_fake_aitk(tmp_path / "ai-toolkit")
    cfg.train.backend = "local"
    cfg.local.aitk_dir = str(aitk)
    cfg.local.python = sys.executable
    monkeypatch.setattr(local_backend_mod, "gpu_for", lambda c: RTX4090)
    monkeypatch.setattr(local_backend_mod.LocalBackend, "check", lambda self, models: {
        "krea2_arch": True, "cuda_available": True, "aitk_version": "0.14.2",
        "models": {m: {"ok": True} for m in models}})
    fake = FakeBackend()
    real_caption = runner_mod.run_captioning
    monkeypatch.setattr(runner_mod, "run_captioning", lambda c, backend=None: real_caption(c, backend=fake))
    return Pipeline(cfg), aitk


def test_local_full_run(local_pipeline, cfg):
    p, _ = local_pipeline
    p.run(poll_seconds=0.05)
    for stage in ("prepare", "caption", "audit", "train", "fetch", "eval", "report"):
        assert p.state.done(stage), stage
    rem = p.state.remote
    assert rem["train_backend"] == "local" and rem["vram_preset"] == "24gb"
    run_root = cfg.outputs_dir / rem["run_id"]

    conf = yaml.safe_load((run_root / "aitk_config.yaml").read_text())["config"]["process"][0]
    assert conf["model"]["quantize"] and conf["model"]["low_vram"] and conf["train"]["cache_text_embeddings"]
    assert conf["datasets"][0]["folder_path"] == str(run_root / "dataset")
    assert "trigger_word" not in conf  # ignored by ai-toolkit with cached text embeddings

    status = json.loads((run_root / "status.json").read_text())
    assert status["state"] == "done" and status["step"] == status["total"] == rem["steps"]
    assert status["loss"] == pytest.approx(1.0 / status["total"], rel=1e-3)

    assert (cfg.run_dir / f"{lora_name(cfg)}.safetensors").read_bytes() == b"final-lora"
    index = json.loads((run_root / "eval" / "index.json").read_text())
    assert {r["status"] for r in index["results"]} == {"done"}
    assert (run_root / "eval" / "lora_00.png").exists() and (run_root / "eval" / "base_00.png").exists()
    assert index["settings"]["model_options"]["quantize"] is True
    html = (cfg.run_dir / "report.html").read_text()
    assert "Krea 2 Turbo evaluation" in html and "Training samples" in html

    pid = rem["local"]["pid"]
    p.run(poll_seconds=0.05)  # finished: nothing relaunched
    assert p.state.remote["local"]["pid"] == pid


def test_local_crash_then_resume(local_pipeline, cfg):
    p, aitk = local_pipeline
    p.prepare()
    p.caption()
    (aitk / "FAIL_ONCE").write_text("1")
    with pytest.raises(RuntimeError, match="simulated crash"):
        p.train(poll_seconds=0.05)
    assert p.state.stage("train")["status"] == "failed"
    run_id = p.state.remote["run_id"]

    p.train(poll_seconds=0.05)  # resumes the same run from its checkpoint
    assert p.state.done("train") and p.state.remote["run_id"] == run_id
    run_root = cfg.outputs_dir / run_id
    status = json.loads((run_root / "status.json").read_text())
    assert status["attempt"] == 2 and status["start_step"] > 250
    assert "Found step 250" in (run_root / "train.log").read_text()

    p.train(poll_seconds=0.05, force=True)  # --force starts a fresh run in a new folder
    assert p.state.remote["run_id"] != run_id
    fresh = json.loads((cfg.outputs_dir / p.state.remote["run_id"] / "status.json").read_text())
    assert fresh["attempt"] == 1 and fresh["state"] == "done"


def test_local_run_on_12gb_card(local_pipeline, cfg, monkeypatch):
    p, _ = local_pipeline
    monkeypatch.setattr(local_backend_mod, "gpu_for", lambda c: RTX3060)
    p.run(poll_seconds=0.05)
    rem = p.state.remote
    assert rem["vram_preset"] == "12gb" and p.state.done("report")
    run_root = cfg.outputs_dir / rem["run_id"]
    proc = yaml.safe_load((run_root / "aitk_config.yaml").read_text())["config"]["process"][0]
    assert proc["model"]["qtype"] == "uint4" and proc["model"]["low_vram"] and proc["model"]["quantize_te"]
    assert proc["datasets"][0]["resolution"] == [512, 768] and proc["train"]["cache_text_embeddings"]
    index = json.loads((run_root / "eval" / "index.json").read_text())
    assert index["settings"]["model_options"]["qtype"] == "uint4"
