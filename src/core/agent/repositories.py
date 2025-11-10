"""Repository abstractions used by the agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from loguru import logger


class SourceConfigRepository:
    """Handles persistence for the sources configuration JSON."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        if not self._path.exists():
            raise FileNotFoundError(f"Sources config not found at {self._path}")
        if not self._path.is_file():
            raise ValueError(f"Sources config path must be a file: {self._path}")

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> Dict[str, Any]:
        with self._path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload.setdefault("reputation_scores", {})
        return payload

    def save(self, config: Dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)
        logger.info("Persisted sources configuration to {}", self._path)

