import logging
import pandas as pd
from typing import List, Dict, Any
from .models import OptimizationResult

logger = logging.getLogger(__name__)

class MLScorer:
    """
    ML Surrogate + Scoring Engine.
    Predicts robustness and suitability of strategy configurations.
    """
    
    def __init__(self):
        self.model = None  # Placeholder for a Scikit-Learn model (e.g. RandomForest)
        self.training_data = []

    def train_surrogate(self, historical_runs: List[OptimizationResult]):
        """
        Trains an ML model to predict strategy performance based on parameters.
        """
        from sklearn.ensemble import RandomForestRegressor
        
        if len(historical_runs) < 5:
            logger.warning("Insufficient data to train ML surrogate.")
            return

        # Conversion to DataFrame for processing
        data = []
        for run in historical_runs:
            row = run.parameters.copy()
            row['sharpe'] = run.metrics.get('sharpe', 0)
            data.append(row)
        
        df = pd.DataFrame(data)
        X = df.drop(columns=['sharpe'])
        y = df['sharpe']
        
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X, y)
        logger.info(f"ML Surrogate trained on {len(df)} samples.")

    def score_results(self, results: List[OptimizationResult]) -> List[OptimizationResult]:
        """
        Calculates robustness scores using the surrogate model.
        """
        if self.model is None:
            logger.warning("ML Surrogate not trained. Using heuristic scoring.")
            # Fallback to heuristic
            for res in results:
                res.robustness_score = res.metrics.get("sharpe", 0.0)
            return sorted(results, key=lambda x: x.robustness_score, reverse=True)

        logger.info(f"Scoring {len(results)} optimization candidates via ML.")
        
        for res in results:
            # Simple robustness measure: predicted Sharpe
            # In a more advanced version, we would sample neighbors and check variance
            features = pd.DataFrame([res.parameters])
            res.robustness_score = float(self.model.predict(features)[0])
            
        return sorted(results, key=lambda x: x.robustness_score, reverse=True)
