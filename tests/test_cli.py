"""CLI behaviour that does not need a project: setup-local without a config, and a clear missing-config error."""

from __future__ import annotations

import pytest

from k2lora.cli import main


def test_setup_local_dry_run_without_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["setup-local", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "k2lora.yaml not found" in out and "==> clone ai-toolkit" in out and "ai-toolkit requirements" in out


@pytest.mark.parametrize("cmd", [["doctor"], ["status"], ["run", "--review"]])
def test_missing_config_message(tmp_path, monkeypatch, capsys, cmd):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(cmd)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "config file not found" in err and "configs/local.yaml" in err
