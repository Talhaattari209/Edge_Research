"""
src/persistence/strategy_state.py
==================================
Persistence layer for active pattern trading setups.
Ensures that the strategy state (signal detection, wait status, etc.) 
survives application restarts.
"""

import json
import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("autonomous_agent.persistence.strategy")

class StrategyStateStore:
    def __init__(self, base_path: str = "DataStore/pattern_breaker"):
        self.base_path = Path(base_path)
        self.state_file = self.base_path / "state.json"
        self._ensure_dir()

    def _ensure_dir(self):
        self.base_path.mkdir(parents=True, exist_ok=True)

    def save_state(self, state: Dict[str, Any]):
        """Saves the current strategy state to a JSON file."""
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=4, default=str)
            logger.debug(f"Strategy state saved to {self.state_file}")
        except Exception as e:
            logger.error(f"Failed to save strategy state: {e}")

    def load_state(self) -> Dict[str, Any]:
        """Loads the strategy state from the JSON file."""
        if not self.state_file.exists():
            return {}
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load strategy state: {e}")
            return {}

    def update_setup(self, setup_id: str, data: Dict[str, Any]):
        """Updates or adds a specific setup in the state."""
        state = self.load_state()
        state[setup_id] = data
        self.save_state(state)

    def delete_setup(self, setup_id: str):
        """Removes a specific setup from the state."""
        state = self.load_state()
        if setup_id in state:
            del state[setup_id]
            self.save_state(state)
