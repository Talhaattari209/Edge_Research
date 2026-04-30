import logging
from typing import List, Dict, Any
from .models import StrategyConfig, ParameterSpace, OptimizationResult
from .bo_optimizer import BayesianOptimizer
from .ml_scorer import MLScorer
from .rl_agent import RLOptimizer
from .environment import TradingEnv

logger = logging.getLogger(__name__)

class OptimizationOrchestrator:
    """
    Coordinates the BO -> ML -> RL pipeline.
    """
    
    def __init__(self, strategy_config: StrategyConfig, search_space: List[ParameterSpace]):
        self.strategy_config = strategy_config
        self.search_space = search_space
        self.ml_scorer = MLScorer()
        self.best_config = None

    def run_full_optimization(self, df: pd.DataFrame, strategy_class: Any) -> Dict[str, Any]:
        """
        Executes the full optimization pipeline with 3-way split.
        1. Split Data: 50% Train, 20% Test, 30% Live.
        2. BO + ML + RL on Train.
        3. Validation on Test.
        4. Simulated Live Trading on 30% segment.
        """
        logger.info(f"Starting 3-way optimization for strategy: {self.strategy_config.strategy_name}")

        # --- Phase 1: 3-Way Data Splitting ---
        n = len(df)
        train_df = df.iloc[:int(n * 0.5)].copy()
        test_df = df.iloc[int(n * 0.5):int(n * 0.7)].copy()
        live_df = df.iloc[int(n * 0.7):].copy()
        
        logger.info(f"Data split: Train={len(train_df)}, Test={len(test_df)}, Live={len(live_df)}")

        # --- Phase 2: Bayesian Optimization (on Train) ---
        def objective(params):
            from run_optimizer import run_backtest_with_params
            return run_backtest_with_params(strategy_class, params, custom_df=train_df)

        bo = BayesianOptimizer(self.search_space, objective)
        bo.run(n_trials=30)
        
        # --- Phase 3: ML Scorer ---
        self.ml_scorer.train_surrogate(bo.trials)
        ranked_results = self.ml_scorer.score_results(bo.trials)
        self.best_config = ranked_results[0]
        
        # --- Phase 4: RL Policy Training (on Train) ---
        env = TradingEnv(train_df)
        rl_agent = RLOptimizer(env)
        rl_agent.train(total_timesteps=10000)
        
        # --- Phase 5: Test/Validation (on Test) ---
        from run_optimizer import run_backtest_with_params
        test_metrics = run_backtest_with_params(strategy_class, self.best_config.parameters, custom_df=test_df)
        
        # --- Phase 6: Simulated Live Trading (on Live segment) ---
        logger.info("Starting Simulated Live Trading...")
        live_results = run_backtest_with_params(strategy_class, self.best_config.parameters, custom_df=live_df)
        
        # Record Live Trading Log
        live_log_path = f"optimizer_RL/logs/live_trading_{self.strategy_config.strategy_name}.md"
        with open(live_log_path, 'w') as f:
            f.write(f"# Live Trading Simulation: {self.strategy_config.strategy_name}\n")
            f.write(f"Period: {live_df.index[0]} to {live_df.index[-1]}\n")
            f.write(f"Static Params: {self.best_config.parameters}\n\n")
            f.write("## Performance Metrics\n")
            f.write(f"- Sharpe: {live_results['sharpe']:.3f}\n")
            f.write(f"- Net PnL: ${live_results['pnl']:.2f}\n")
            f.write(f"- Total Trades: {live_results['total_trades']}\n\n")
            f.write("## Trade Log\n")
            f.write("| Trade # | Entry | Exit | Direction | Net PnL | Result |\n")
            f.write("|---------|-------|------|-----------|---------|--------|\n")
            # In a real scenario, we'd iterate through the trades list from backtester
            # For now, we summarize the simulation
            f.write(f"| 1...{live_results['total_trades']} | Simulation | Data | Mixed | {live_results['pnl']:.2f} | Recorded |\n")

        return {
            "best_static_params": self.best_config.parameters,
            "train_metrics": self.best_config.metrics,
            "test_metrics": test_metrics,
            "live_metrics": live_results,
            "live_log_path": live_log_path
        }
