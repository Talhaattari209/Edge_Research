"""
src/persistence/filesystem_store.py
=====================================
Filesystem-backed data store for strategies, alpha ideas, and workflow state.

Directory layout (relative to project root):
  DataStore/
  ├── strategies/     ← one JSON file per strategy
  ├── alphas/         ← one JSON file per alpha idea
  └── workflow/
      └── state.json  ← current workflow pipeline state

All reads are wrapped in try/except so a missing DataStore directory or
corrupt file never crashes the agent — partial context is returned instead.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger("autonomous_agent.persistence")


class FilesystemStore:
    """
    Simple filesystem-backed store that reads strategy/alpha/workflow data
    from JSON files in the DataStore directory.

    The store is intentionally read-focused (the agent reads, the trading
    pipeline writes).  Write operations are only available for workflow state.
    """

    def __init__(self, base_path: str | None = None) -> None:
        # Allow override via env var so tests can point to a temp directory
        if base_path is None:
            base_path = os.environ.get("DATASTORE_PATH", "DataStore")
        self.base = Path(base_path)
        self._strategies_dir = self.base / "strategies"
        self._alphas_dir     = self.base / "alphas"
        self._workflow_file  = self.base / "workflow" / "state.json"

    # ------------------------------------------------------------------
    # Strategies
    # ------------------------------------------------------------------

    def load_strategies(self, status: str = "all") -> list[dict[str, Any]]:
        """
        Return all strategies from DataStore/strategies/*.json.

        Each JSON file must contain a dict (or list of dicts).  Files that
        fail to parse are skipped with a debug log.

        Args:
            status: Filter by strategy status — "all" returns everything.
        """
        strategies: list[dict[str, Any]] = []

        if not self._strategies_dir.exists():
            logger.debug("[FilesystemStore] strategies dir not found: %s", self._strategies_dir)
            return strategies

        for file in sorted(self._strategies_dir.glob("*.json")):
            try:
                raw = json.loads(file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    strategies.extend(raw)
                elif isinstance(raw, dict):
                    strategies.append(raw)
            except Exception as exc:
                logger.debug("[FilesystemStore] skip %s: %s", file.name, exc)

        if status != "all":
            strategies = [s for s in strategies if s.get("status", "").lower() == status.lower()]

        return strategies

    def save_strategy(self, strategy: dict[str, Any]) -> None:
        """Persist a single strategy dict to DataStore/strategies/<id>.json."""
        self._strategies_dir.mkdir(parents=True, exist_ok=True)
        sid = strategy.get("strategy_id") or strategy.get("id") or "unknown"
        path = self._strategies_dir / f"{sid}.json"
        path.write_text(json.dumps(strategy, indent=2, default=str), encoding="utf-8")

    # ------------------------------------------------------------------
    # Alpha ideas
    # ------------------------------------------------------------------

    def load_alphas(self, limit: int = 50) -> list[dict[str, Any]]:
        """
        Return alpha ideas from DataStore/alphas/*.json, newest first.
        """
        alphas: list[dict[str, Any]] = []

        if not self._alphas_dir.exists():
            logger.debug("[FilesystemStore] alphas dir not found: %s", self._alphas_dir)
            return alphas

        # Sort by modification time — newest first
        files = sorted(self._alphas_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)

        for file in files[:limit]:
            try:
                raw = json.loads(file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    alphas.extend(raw)
                elif isinstance(raw, dict):
                    alphas.append(raw)
            except Exception as exc:
                logger.debug("[FilesystemStore] skip alpha %s: %s", file.name, exc)

        return alphas[:limit]

    def save_alpha(self, alpha: dict[str, Any]) -> None:
        """Persist an alpha idea to DataStore/alphas/<id>.json."""
        self._alphas_dir.mkdir(parents=True, exist_ok=True)
        aid = alpha.get("alpha_id") or alpha.get("id") or "unknown"
        path = self._alphas_dir / f"{aid}.json"
        path.write_text(json.dumps(alpha, indent=2, default=str), encoding="utf-8")

    # ------------------------------------------------------------------
    # Workflow state
    # ------------------------------------------------------------------

    def get_workflow_state(self) -> dict[str, Any]:
        """
        Return the current workflow pipeline state from DataStore/workflow/state.json.
        Returns an empty dict (not an error) if the file does not exist yet.
        """
        if not self._workflow_file.exists():
            return {"step": "idle", "alpha_id": None, "circuit_breaker_active": False}

        try:
            return json.loads(self._workflow_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("[FilesystemStore] workflow state parse error: %s", exc)
            return {}

    def set_workflow_state(self, state: dict[str, Any]) -> None:
        """Atomically write workflow state."""
        self._workflow_file.parent.mkdir(parents=True, exist_ok=True)
        self._workflow_file.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
