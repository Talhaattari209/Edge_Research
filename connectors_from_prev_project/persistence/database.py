"""
src/persistence/database.py
============================
Persistent JSON-based store for the Autonomous Agent's memory.
Tracks strategies, positions snapshots (including broker IDs), and execution trades.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("autonomous_agent.persistence.database")

class AgentDatabase:
    """
    Handles three main collections stored in DataStore/autonomous_agent/:
      1. strategies.json  - strategy registry & lifecycle
      2. positions.json   - local sync of broker positions
      3. trades.json      - immutable execution log (P&L source of truth)
    """

    def __init__(self, datastore_path: str | None = None) -> None:
        if datastore_path is None:
            datastore_path = os.environ.get("AGENT_DATASTORE_PATH", "DataStore/autonomous_agent")
        
        self.root = Path(datastore_path)
        self.root.mkdir(parents=True, exist_ok=True)
        
        self.strat_file = self.root / "strategies.json"
        self.pos_file   = self.root / "positions.json"
        self.trade_file = self.root / "trades.json"

    def _load(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.error("Failed to load %s: %s", path.name, exc)
            return []

    def _save(self, path: Path, data: list[dict]) -> None:
        try:
            path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        except Exception as exc:
            logger.error("Failed to save %s: %s", path.name, exc)

    # ------------------------------------------------------------------
    # Strategies
    # ------------------------------------------------------------------

    def add_strategy(self, data: dict) -> str:
        s_id = data.get("strategy_id") or f"strat_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        data["strategy_id"] = s_id
        data["created_at"] = data.get("created_at") or datetime.now(timezone.utc).isoformat()
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        
        strats = self._load(self.strat_file)
        # Upsert
        exists = False
        for i, s in enumerate(strats):
            if s["strategy_id"] == s_id:
                strats[i] = {**s, **data}
                exists = True
                break
        if not exists:
            strats.append(data)
        
        self._save(self.strat_file, strats)
        return s_id

    def list_strategies(self, status: str | None = None) -> list[dict]:
        strats = self._load(self.strat_file)
        if status:
            return [s for s in strats if s.get("status") == status]
        return strats

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def upsert_position(self, data: dict) -> None:
        broker_pos_id = str(data.get("broker_pos_id"))
        if not broker_pos_id:
            logger.warning("Attempted to upsert position without broker_pos_id")
            return
            
        data["last_updated"] = datetime.now(timezone.utc).isoformat()
        positions = self._load(self.pos_file)
        
        exists = False
        for i, p in enumerate(positions):
            if str(p.get("broker_pos_id")) == broker_pos_id:
                positions[i] = {**p, **data}
                exists = True
                break
        if not exists:
            if "position_id" not in data:
                data["position_id"] = f"pos_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
            if "opened_at" not in data:
                data["opened_at"] = datetime.now(timezone.utc).isoformat()
            positions.append(data)
            
        self._save(self.pos_file, positions)

    def list_positions(self, status: str = "open") -> list[dict]:
        positions = self._load(self.pos_file)
        if status != "all":
            return [p for p in positions if p.get("status") == status]
        return positions

    def close_position(self, broker_pos_id: str, close_price: float, realized_pl: float) -> None:
        positions = self._load(self.pos_file)
        for p in positions:
            if str(p.get("broker_pos_id")) == str(broker_pos_id):
                p["status"] = "closed"
                p["closed_at"] = datetime.now(timezone.utc).isoformat()
                p["current_price"] = close_price
                p["realized_pl"] = realized_pl
                break
        self._save(self.pos_file, positions)

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------

    def log_trade(self, data: dict) -> str:
        t_id = f"trade_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        data["trade_id"] = t_id
        data["executed_at"] = data.get("executed_at") or datetime.now(timezone.utc).isoformat()
        
        trades = self._load(self.trade_file)
        trades.append(data)
        self._save(self.trade_file, trades)
        return t_id

    def list_trades(self, broker: str | None = None, limit: int = 50) -> list[dict]:
        trades = self._load(self.trade_file)
        if broker:
            trades = [t for t in trades if t.get("broker") == broker]
        return trades[-limit:]

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------

    def pnl_summary(self, broker: str | None = None) -> dict:
        trades = self._load(self.trade_file)
        if broker:
            trades = [t for t in trades if t.get("broker") == broker]
            
        pl_trades = [t for t in trades if t.get("realized_pl") is not None]
        total_pl  = sum(t.get("realized_pl", 0) for t in pl_trades)
        wins      = [t for t in pl_trades if t.get("realized_pl", 0) > 0]
        losses    = [t for t in pl_trades if t.get("realized_pl", 0) < 0]
        
        return {
            "total_trades":      len(trades),
            "trades_with_pl":    len(pl_trades),
            "winning_trades":    len(wins),
            "losing_trades":     len(losses),
            "total_realized_pl": total_pl,
            "avg_pl_per_trade":  total_pl / len(pl_trades) if pl_trades else 0,
            "hit_rate":          len(wins) / len(pl_trades) if pl_trades else 0,
        }

    def full_summary(self) -> str:
        strats = self.list_strategies()
        prod_strats = [s for s in strats if s.get("status") == "production"]
        pos    = self.list_positions(status="open")
        pnl    = self.pnl_summary()
        
        return (
            f"LocalDB: strategies={len(strats)} (prod={len(prod_strats)}) | "
            f"open_positions={len(pos)} | "
            f"trades={pnl['total_trades']} realised_pl={pnl['total_realized_pl']:.2f} "
            f"hit_rate={pnl['hit_rate']*100:.1f}%"
        )
