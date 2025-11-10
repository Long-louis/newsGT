import json
from pathlib import Path

import pytest

from src.core.agent.repositories import SourceConfigRepository


def test_source_repository_load_adds_reputation_scores(tmp_path: Path):
    payload = {"tiers": {"official": {"domains": []}}}
    config_path = tmp_path / "sources.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")

    repo = SourceConfigRepository(config_path)
    loaded = repo.load()

    assert "reputation_scores" in loaded
    assert isinstance(loaded["reputation_scores"], dict)


def test_source_repository_save_persists_changes(tmp_path: Path):
    payload = {"tiers": {}, "reputation_scores": {"example.com": 0.9}}
    config_path = tmp_path / "sources.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")

    repo = SourceConfigRepository(config_path)
    updated = repo.load()
    updated["reputation_scores"]["newsite.com"] = 0.5

    repo.save(updated)

    reloaded = json.loads(config_path.read_text(encoding="utf-8"))
    assert reloaded["reputation_scores"]["newsite.com"] == 0.5

