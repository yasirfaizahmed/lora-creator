"""The Modal app must import with only stdlib + modal (that is what the container sees) and register every function."""

import importlib
import os
import subprocess
import sys


def test_modal_app_definition(monkeypatch):
    monkeypatch.setenv("K2LORA_MODAL_APP", "k2-test")
    monkeypatch.setenv("K2LORA_DATA_VOLUME", "k2-test-data")
    from k2lora.remote import modal_app

    modal_app = importlib.reload(modal_app)
    assert modal_app.app.name == "k2-test"
    assert modal_app.CACHE_VOLUME == "k2-test-data-cache"
    import modal

    for fn in (modal_app.check_setup, modal_app.train, modal_app.evaluate):
        assert isinstance(fn, modal.Function)
    assert isinstance(modal_app.QwenCaptioner, modal.Cls)


def test_modal_app_needs_no_third_party_imports():
    code = (
        "import sys, builtins\n"
        "real = builtins.__import__\n"
        "def guard(name, *a, **k):\n"
        "    top = name.split('.')[0]\n"
        "    if top in {'yaml','pydantic','PIL','imagehash','anthropic','fal_client','torch','transformers'}:\n"
        "        raise ImportError('forbidden at import time: ' + name)\n"
        "    return real(name, *a, **k)\n"
        "builtins.__import__ = guard\n"
        "import k2lora.remote.modal_app\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy())
    assert out.returncode == 0, out.stderr
