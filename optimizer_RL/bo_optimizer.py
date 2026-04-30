import logging
from typing import List, Dict, Any, Callable
from .models import ParameterSpace, OptimizationResult

logger = logging.getLogger(__name__)

class BayesianOptimizer:
    """
    Handles static parameter optimization using Bayesian search principles.
    Focuses on finding optimal MACD, RSI, SL, and TP values.
    """
    
    def __init__(self, search_space: List[ParameterSpace], objective_func: Callable):
        self.search_space = search_space
        self.objective_func = objective_func
        self.best_params = None
        self.best_score = -float('inf')
        self.trials = []

    def run(self, n_trials: int = 50, offset: int = 0) -> OptimizationResult:
        """
        Runs the optimization process.
        'offset' is used to ensure different parameters are suggested in repeated runs.
        """
        logger.info(f"Starting Bayesian Optimization with {n_trials} trials (offset={offset}).")
        
        for i in range(n_trials):
            params = self._suggest_parameters(i + offset)
            metrics = self.objective_func(params)
            
            score = metrics.get("sharpe", 0.0)
            trial_result = OptimizationResult(
                parameters=params,
                metrics=metrics,
                regime="unknown",
                robustness_score=0.0
            )
            self.trials.append(trial_result)
            
            if score > self.best_score:
                self.best_score = score
                self.best_params = params
                logger.info(f"New best score: {self.best_score} with params: {params}")

        return self.get_best_result()

    def _suggest_parameters(self, trial_idx: int) -> Dict[str, Any]:
        """
        Suggests parameters for the next trial.
        Uses a combination of grid-like steps and randomization to ensure diversity.
        """
        suggested = {}
        import random
        # Use trial_idx as seed for reproducibility within a run if desired, 
        # or just use random for exploration.
        rng = random.Random(trial_idx) 

        for p in self.search_space:
            if p.type == 'int':
                suggested[p.name] = rng.randint(int(p.low), int(p.high))
            elif p.type == 'float':
                suggested[p.name] = rng.uniform(p.low, p.high)
            elif p.choices:
                suggested[p.name] = rng.choice(p.choices)
        return suggested

    def get_best_result(self) -> OptimizationResult:
        if not self.trials:
            raise ValueError("No trials have been run yet.")
        
        best = max(self.trials, key=lambda x: x.metrics.get("sharpe", 0.0))
        return best
