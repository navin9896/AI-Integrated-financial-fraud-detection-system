from sklearn.ensemble import IsolationForest
import numpy as np
import pandas as pd
import logging
from src import config
from src import utils

logger = logging.getLogger(__name__)

class AnomalyFraudModel:
    """Unsupervised Isolation Forest model for detecting unknown fraud signatures."""
    
    def __init__(self):
        self.model = None
        self.min_decision = -0.5
        self.max_decision = 0.5
        
    def train(self, X_train: pd.DataFrame) -> IsolationForest:
        """Train Isolation Forest on training data."""
        logger.info("Initializing unsupervised training (Isolation Forest)...")
        
        self.model = IsolationForest(
            n_estimators=config.IFOREST_N_ESTIMATORS,
            contamination=config.IFOREST_CONTAMINATION,
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )
        
        logger.info("Fitting Isolation Forest model on training set...")
        self.model.fit(X_train)
        
        # Calculate decision function statistics on training set to normalize scores later
        dec_scores = self.model.decision_function(X_train)
        self.min_decision = float(np.min(dec_scores))
        self.max_decision = float(np.max(dec_scores))
        
        logger.info("Isolation Forest fitted. Min decision score: %.4f, Max decision score: %.4f", 
                    self.min_decision, self.max_decision)
        
        # Save model and decision boundary stats
        model_path = config.TRAINED_MODELS_DIR / "isolation_forest.joblib"
        utils.save_artifact({
            "model": self.model,
            "min_decision": self.min_decision,
            "max_decision": self.max_decision
        }, model_path)
        
        return self.model
        
    def predict_anomaly_score(self, X: pd.DataFrame) -> np.ndarray:
        """Compute normalized anomaly score.
        
        Returns:
            Scores in range [0, 1] where closer to 1 is highly anomalous.
        """
        if self.model is None:
            model_path = config.TRAINED_MODELS_DIR / "isolation_forest.joblib"
            logger.info("Loading pre-trained Isolation Forest model from %s", model_path)
            state = utils.load_artifact(model_path)
            self.model = state["model"]
            self.min_decision = state["min_decision"]
            self.max_decision = state["max_decision"]
            
        # decision_function returns scores: lower values mean more anomalous (negative values).
        # We normalize this so that lower decision score -> higher anomaly score (near 1.0).
        dec_scores = self.model.decision_function(X)
        
        # Normalize to [0, 1] range: 0.0 means normal (highest decision score), 1.0 means anomaly (lowest decision score)
        # Avoid division by zero
        range_val = (self.max_decision - self.min_decision) if (self.max_decision - self.min_decision) > 0 else 1.0
        normalized_scores = 1.0 - ((dec_scores - self.min_decision) / range_val)
        
        # Clip just in case test values exceed train bounds
        normalized_scores = np.clip(normalized_scores, 0.0, 1.0)
        
        return normalized_scores
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary anomaly flags (1: anomaly, 0: normal)."""
        if self.model is None:
            self.predict_anomaly_score(X) # forces loading
            
        # sklearn outputs: -1 for anomaly, 1 for normal
        preds = self.model.predict(X)
        binary_anomalies = np.where(preds == -1, 1, 0)
        
        # Log anomaly summary
        anomaly_count = np.sum(binary_anomalies)
        pct = (anomaly_count / len(X)) * 100
        logger.info("Anomaly detection summary: detected %d anomalies out of %d samples (%.2f%%)", 
                    anomaly_count, len(X), pct)
                    
        return binary_anomalies
