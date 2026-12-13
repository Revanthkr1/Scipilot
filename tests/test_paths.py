from pathlib import Path

from scipilot.core import paths


def test_default_is_kaggle(monkeypatch):
    monkeypatch.delenv("SCIPILOT_WORK", raising=False)
    assert paths.work_dir() == Path("/kaggle/working")
    assert paths.artifacts_dir() == Path("/kaggle/working/scipilot/artifacts")


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("SCIPILOT_WORK", str(tmp_path))
    assert paths.work_dir() == tmp_path
    assert paths.splits_dir() == tmp_path / "scipilot" / "splits"
