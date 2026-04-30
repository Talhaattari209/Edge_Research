from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field

class ParameterSpace(BaseModel):
    """Defines the search space for Bayesian Optimization."""
    name: str
    type: str  # 'int', 'float', 'categorical'
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Optional[List[Any]] = None

class StrategyConfig(BaseModel):
    """Configuration for a trading strategy."""
    strategy_name: str
    symbols: List[str]
    parameters: Dict[str, Any]
    timeframe: str = "1h"

class OptimizationResult(BaseModel):
    """Result of a single optimization run."""
    parameters: Dict[str, Any]
    metrics: Dict[str, float]  # Sharpe, PnL, Drawdown, etc.
    regime: str
    robustness_score: float = 0.0

class RLAction(BaseModel):
    """Action taken by the RL Agent."""
    action_type: str  # 'hold', 'buy', 'sell', 'scale_in', 'scale_out', 'close'
    size_multiplier: float = 1.0
    stop_loss_adj: Optional[float] = None
    take_profit_adj: Optional[float] = None
