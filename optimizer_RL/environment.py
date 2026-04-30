import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)

import gymnasium as gym
from gymnasium import spaces

class TradingEnv(gym.Env):
    """
    Gym-like Environment for Reinforcement Learning.
    Wraps the existing backtester logic to provide a sequential decision interface.
    """
    
    def __init__(self, data: pd.DataFrame, initial_balance: float = 10000.0):
        super(TradingEnv, self).__init__()
        self.data = data.select_dtypes(include=[np.number]) # Only numeric columns
        self.initial_balance = initial_balance
        
        # Define observation space and action space
        # Observation: The current candle's numeric features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(len(self.data.columns),), dtype=np.float32
        )
        # Actions: 0: Hold, 1: Buy, 2: Sell, 3: Close
        self.action_space = spaces.Discrete(4)
        
        self.reset()

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment to the beginning of the data."""
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.position = 0  # 0: None, 1: Long, -1: Short
        self.entry_price = 0.0
        self.history = []
        return self._get_observation(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one step in the environment.
        Returns: (observation, reward, terminated, truncated, info)
        """
        if self.current_step >= len(self.data) - 1:
            return self._get_observation(), 0, True, False, {}

        # 1. Update State based on Action
        prev_equity = self.equity
        current_price = self.data.iloc[self.current_step]['close']
        
        # Action Logic
        if action == 1: # Buy
            if self.position == 0:
                self.position = 1
                self.entry_price = current_price
        elif action == 2: # Sell
            if self.position == 0:
                self.position = -1
                self.entry_price = current_price
        elif action == 3: # Close
            self.position = 0
            self.entry_price = 0.0

        # 2. Advance time
        self.current_step += 1
        new_price = self.data.iloc[self.current_step]['close']
        
        # 3. Calculate Reward
        if self.position == 1:
            self.equity = self.balance * (new_price / self.entry_price if self.entry_price > 0 else 1.0)
        elif self.position == -1:
            self.equity = self.balance * (2.0 - new_price / self.entry_price if self.entry_price > 0 else 1.0)
        else:
            self.equity = self.balance
            
        reward = (self.equity - prev_equity) / prev_equity
        
        # 4. Check if finished
        terminated = self.current_step >= len(self.data) - 1
        truncated = False
        
        return self._get_observation(), reward, terminated, truncated, {"equity": self.equity}

    def _get_observation(self) -> np.ndarray:
        """Returns the current state observation."""
        return self.data.iloc[self.current_step].values
