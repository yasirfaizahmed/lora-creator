"""Local Qwen3-VL captioning: worker protocol, the client backend (real subprocess, fake model), and caption lint."""

from __future__ import annotations

import io
import json
import sys
import textwrap

import pytest

import k2lora
from k2lora.caption.backends import LocalVLMBackend
from k2lora.caption.lint import fix_caption, lint_caption
from k2lora.caption.pipeline import run_captioning
from k2lora.gpu.vlm import MARKER, serve
from k2lora.prepare import prepare_dataset

PROFILE = {
    "class_word": "woman", "identity_summary": "A woman with a short silver bob and amber eyes.",
    "identity_traits": ["short silver bob", "amber eyes"], "variable_traits": ["outfits"], "signature_outfit": "",
    "art_style": "photograph", "style_is_consistent": True, "suggested_trigger": "silverfox",
    "test_prompts": ["[trigger], a woman, rowing a boat at dawn, photograph"], "dataset_warnings": [],
}
CAPTION = {
    "caption": "[trigger], a woman, masterpiece, stands on a pier in a yellow raincoat, overcast light, photograph",
    "shot": "full body", "view": "front", "expression": "neutral", "outfit": "yellow raincoat", "pose": "standing",
    "setting": "pier", "lighting": "overcast", "medium": "photograph", "character_present": True, "issues": [],
    "keep": True,
}

FAKE_WORKER = textwrap.dedent(f"""
    import base64, io, json, sys
    from PIL import Image
    from k2lora.gpu.vlm import serve

    PROFILE = {json.dumps(PROFILE)!r}
    CAPTION = {json.dumps(CAPTION)!r}

    class Fake:
        calls = 0
        def describe(self):
            return {{"model": "fake-qwen", "quantize": "4bit"}}
        def generate(self, requests):
            out = []
            for r in requests:
                for b in r["images"]:
                    Image.open(io.BytesIO(base64.b64decode(b))).verify()
                assert "JSON schema" in r["text"]
                Fake.calls += 1
                if "character profile" in r["text"]:
                    out.append("```json\\n" + PROFILE + "\\n```")
                elif Fake.calls == 2:
                    out.append("Sure! Here is the caption: none")   # malformed once -> repair retry
                else:
                    if Fake.calls == 3:  # the retry carries the validation error back to the model
                        assert "previous answer was rejected" in r["text"]
                    out.append(CAPTION)
            return out

    sys.exit(serve(Fake()))
""")


def test_serve_protocol():
    class Echo:
        def generate(self, requests):
            if requests and requests[0].get("boom"):
                raise ValueError("bad")
            return [r["text"].upper() for r in requests]

    inp = io.StringIO("\n".join([
        json.dumps({"id": 1, "requests": [{"text": "hi"}]}),
        "not json",
        json.dumps({"id": 2, "requests": [{"text": "x", "boom": True}]}),
        json.dumps({"op": "shutdown", "id": 3}),
        json.dumps({"id": 4, "requests": [{"text": "never"}]}),
    ]) + "\n")
    out = io.StringIO()
    serve(Echo(), inp, out)
    msgs = [json.loads(l[len(MARKER):]) for l in out.getvalue().splitlines()]
    assert msgs[0] == {"ready": True}
    assert msgs[1] == {"id": 1, "outputs": ["HI"]}
    assert msgs[2]["error"].startswith("bad request")
    assert msgs[3] == {"id": 2, "error": "ValueError: bad"}
    assert msgs[4] == {"id": 3, "bye": True} and len(msgs) == 5


@pytest.fixture(autouse=True)
def _importable_worker(monkeypatch):
    # the worker subprocess must import this checkout of k2lora
    from pathlib import Path

    monkeypatch.setenv("PYTHONPATH", str(Path(k2lora.__file__).resolve().parent.parent))


def test_local_backend_end_to_end(cfg, tmp_path):
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER)
    cfg.caption.backend = "local"
    prepare_dataset(cfg)
    backend = LocalVLMBackend(cfg, worker_cmd=[sys.executable, str(worker)])
    try:
        summary = run_captioning(cfg, backend=backend)
    finally:
        backend.close()
    assert backend.proc is None
    assert summary.failed == 0 and summary.captioned == summary.total == 6
    txt = sorted(cfg.dataset_dir.glob("*.txt"))[0].read_text().strip()
    # quality tag removed by fix_caption, trigger substituted, identity traits absent
    assert txt == "mira_k2, a woman, stands on a pier in a yellow raincoat, overcast light, photograph"
    recs = [json.loads(l) for l in (cfg.run_dir / "captions.jsonl").read_text().splitlines()]
    assert all(r["label"]["outfit"] == "yellow raincoat" for r in recs)
    assert all(r["lint"] == [] for r in recs)


def test_local_backend_reports_dead_worker(cfg, tmp_path):
    worker = tmp_path / "dead.py"
    worker.write_text("import sys; print('loading failed', file=sys.stderr); sys.exit(3)")
    backend = LocalVLMBackend(cfg, worker_cmd=[sys.executable, str(worker)])
    with pytest.raises(Exception, match="did not start"):
        backend._generate([{"text": "x", "images": []}])


# ----------------------------------------------------------------------------- lint
def test_fix_caption():
    assert fix_caption("mira_k2, a woman, masterpiece, best quality, walking a dog, 8k") == \
        "mira_k2, a woman, walking a dog"
    assert fix_caption("mira_k2, a woman. The image shows the woman reading.") == \
        "mira_k2, a woman. The woman reading."
    mid = "mira_k2, a woman, and the image shows her reading"
    assert fix_caption(mid) == mid  # mid-sentence: left for review, not rewritten


def test_lint_caption():
    traits = ["short silver bob with blunt bangs", "amber eyes", "freckles"]
    clean = "mira_k2, a woman, sits on a stone wall in a denim jacket, eating an apple, warm evening light, photograph"
    assert lint_caption(clean, trigger="mira_k2", identity_traits=traits) == []

    leak = "mira_k2, a woman with amber eyes and freckles, stands in a beautiful garden wearing a green dress, photograph"
    issues = lint_caption(leak, trigger="mira_k2", identity_traits=traits)
    assert any("amber eyes" in i and "freckles" in i for i in issues)
    assert any("subjective words: beautiful" in i for i in issues)
    assert not [i for i in lint_caption(leak, trigger="mira_k2", identity_traits=traits, omit_identity=False)
                if "identity" in i]

    tags = "mira_k2, 1girl, solo, smile, outdoors, tree, sky, jacket, jeans, standing"
    assert any("tag list" in i for i in lint_caption(tags, trigger="mira_k2"))
    assert any("long" in i for i in lint_caption("mira_k2, a woman, " + "word " * 200, trigger="mira_k2", max_words=90))
