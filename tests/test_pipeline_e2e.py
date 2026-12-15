"""Full `k2lora run` against a simulated Modal (local-dir volume + fake GPU functions).

The real ModalBackend client code (upload, poll, status, download filtering, final-LoRA lookup)
runs unchanged; only the Modal SDK objects underneath are replaced.
"""

from __future__ import annotations

import io
import json
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
from modal.types import FileEntryType

from k2lora.runner import Pipeline, lora_name
from k2lora.train.modal_backend import ModalBackend

from .conftest import FakeBackend, make_image


class FakeVolume:
    def __init__(self, root: Path):
        self.root = root

    def _p(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    def listdir(self, prefix, recursive=False):
        base = self._p(prefix)
        if not base.exists():
            raise FileNotFoundError(prefix)
        return [types.SimpleNamespace(path=str(p.relative_to(self.root)), type=FileEntryType.FILE)
                for p in base.rglob("*") if p.is_file()]

    def read_file(self, path):
        p = self._p(path)
        if not p.exists():
            raise FileNotFoundError(path)
        yield p.read_bytes()

    @contextmanager
    def batch_upload(self, force=False):
        vol = self

        class Batch:
            def put_file(self, src, remote):
                dst = vol._p(remote)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.getvalue() if isinstance(src, io.BytesIO) else Path(src).read_bytes())

        yield Batch()


class FakeRemote:
    """Behaves like the deployed functions in remote/modal_app.py."""

    def __init__(self, vol: FakeVolume, name: str):
        self.vol, self.calls, self.polls = vol, [], 0
        self.name = name

    def check_setup(self, models):
        return {"aitk_dir": True, "krea2_arch": True, "aitk_version": "VERSION = '0.14.2'",
                "models": {m: {"ok": True, "safetensors": ["x.safetensors"]} for m in models}}

    def train(self, run_rel):
        self.calls.append(("train", run_rel))
        conf = (self.vol._p(run_rel) / "aitk_config.yaml").read_text()
        assert "arch: krea2" in conf and f"/data/{run_rel}/dataset" in conf
        out = self.vol._p(run_rel) / "output" / self.name
        (out / "samples").mkdir(parents=True)
        (out / f"{self.name}.safetensors").write_bytes(b"final-lora")
        (out / f"{self.name}_000000250.safetensors").write_bytes(b"ckpt")
        (out / "optimizer.pt").write_bytes(b"x" * 100)
        for step in (0, 250):
            for j in range(2):
                make_image(out / "samples" / f"1734300000__{step:09d}_{j}.jpg", size=(64, 64), seed=step + j)
        (self.vol._p(run_rel) / "status.json").write_text(json.dumps({"state": "done", "step": 1250, "total": 1250}))
        (self.vol._p(run_rel) / "train.log").write_text("ok\n")

    def evaluate(self, run_rel, lora_rel, prompts, settings):
        assert self.vol._p(lora_rel).exists() and settings["model"] == "krea/Krea-2-Turbo"
        eval_dir = self.vol._p(run_rel) / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        results = []
        for i, p in enumerate(prompts):
            for tag in ("lora", "base"):
                make_image(eval_dir / f"{tag}_{i:02d}.png", size=(64, 64), seed=i)
                results.append({"variant": tag, "index": i, "prompt": p, "status": "done", "file": f"{tag}_{i:02d}.png"})
        index = {"settings": settings, "lora": lora_rel, "results": results}
        (eval_dir / "index.json").write_text(json.dumps(index))
        return index


class FakeModalModule:
    class exception:
        class TimeoutError(Exception):
            pass

    def __init__(self, remote: FakeRemote):
        self.remote = remote
        outer = self

        class FunctionCall:
            @staticmethod
            def from_id(call_id):
                class Call:
                    def get(self, timeout=None):
                        outer.remote.polls += 1
                        if outer.remote.polls < 2:
                            raise outer.exception.TimeoutError()
                        return {"state": "done"}

                    def cancel(self, terminate_containers=False):
                        pass

                return Call()

        self.FunctionCall = FunctionCall


def make_fake_modal(cfg, vol_root: Path) -> tuple[ModalBackend, FakeRemote]:
    vol = FakeVolume(vol_root)
    remote = FakeRemote(vol, lora_name(cfg))
    mb = ModalBackend.__new__(ModalBackend)
    mb.cfg, mb.env, mb.volume, mb.modal = cfg, None, vol, FakeModalModule(remote)
    mb.deploy = lambda: None

    def _fn(name, **opts):
        fn = getattr(remote, name)
        return types.SimpleNamespace(remote=fn, spawn=lambda *a: (fn(*a), types.SimpleNamespace(object_id="fc-123"))[1])

    mb._fn = _fn
    return mb, remote


@pytest.fixture
def pipeline(cfg, tmp_path, monkeypatch):
    import k2lora.runner as runner_mod

    fake_backend = FakeBackend()
    real_caption = runner_mod.run_captioning
    monkeypatch.setattr(runner_mod, "run_captioning", lambda c, backend=None: real_caption(c, backend=fake_backend))
    p = Pipeline(cfg)
    p._modal, remote = make_fake_modal(cfg, tmp_path / "volume")
    return p, remote


def test_run_review_stops_before_training(pipeline):
    p, remote = pipeline
    p.run(review=True, poll_seconds=0)
    assert p.state.done("caption") and p.state.done("audit")
    assert not remote.calls


def test_full_run_and_resume(pipeline, cfg):
    p, remote = pipeline
    p.run(poll_seconds=0)

    for stage in ("prepare", "caption", "audit", "train", "fetch", "eval", "report"):
        assert p.state.done(stage), stage
    lora = cfg.run_dir / f"{lora_name(cfg)}.safetensors"
    assert lora.read_bytes() == b"final-lora"
    out = cfg.outputs_dir / p.state.remote["run_id"]
    # checkpoints, optimizer state and the dataset copy are not downloaded by default
    assert not list(out.rglob("*_000000250.safetensors")) and not list(out.rglob("*.pt"))
    assert not (out / "dataset").exists()
    assert len(list(out.rglob("samples/*.jpg"))) == 4
    html = (cfg.run_dir / "report.html").read_text()
    assert "Krea 2 Turbo evaluation" in html and "eval/lora_00.png" in html and "Training samples" in html
    assert html.count("<div class='card'>") == 6

    # resuming is a no-op: nothing is relaunched
    p.run(poll_seconds=0)
    assert len(remote.calls) == 1

    # fetching checkpoints later works too
    p.fetch(include_checkpoints=True)
    assert list(out.rglob("*_000000250.safetensors"))
