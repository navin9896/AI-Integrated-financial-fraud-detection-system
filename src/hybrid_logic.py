import numpy as np
import logging
from sklearn.metrics import f1_score, recall_score, precision_score
from src import config
from src import utils

logger = logging.getLogger(__name__)

class HybridDecisionLogic:
    """Fuses supervised probabilities and unsupervised anomaly scores for optimal fraud classification."""
    
    def __init__(self):
        # Load default parameters from config
        self.strategy = config.HYBRID_STRATEGY
        self.xgb_threshold = config.XGB_PROB_THRESHOLD
        self.if_threshold = config.IF_ANOMALY_SCORE_THRESHOLD
        self.weight_xgb = config.WEIGHT_XGB
        self.weight_if = config.WEIGHT_IF
        self.combined_threshold = config.HYBRID_COMBINED_THRESHOLD
        
    def predict(self, xgb_probs: np.ndarray, anomaly_scores: np.ndarray) -> np.ndarray:
        """Combine XGBoost probabilities and Isolation Forest anomaly scores.
        
        Args:
            xgb_probs: Array of supervised fraud probabilities
            anomaly_scores: Array of normalized anomaly scores in range [0, 1]
            
        Returns:
            Binary array of fraud labels (0 or 1)
        """
        if self.strategy == "OR":
            # Classify as fraud if EITHER XGB probability is high OR anomaly is strong
            preds = (xgb_probs >= self.xgb_threshold) | (anomaly_scores >= self.if_threshold)
            return preds.astype(int)
            
        elif self.strategy == "WEIGHTED":
            # Linear combination
            combined_scores = (self.weight_xgb * xgb_probs) + (self.weight_if * anomaly_scores)
            preds = (combined_scores >= self.combined_threshold)
            return preds.astype(int)
            
        else:
            raise ValueError(f"Unknown hybrid fusion strategy: {self.strategy}")
            
    def get_combined_score(self, xgb_probs: np.ndarray, anomaly_scores: np.ndarray) -> np.ndarray:
        """Returns the weighted combined score for UI confidence displays."""
        return (self.weight_xgb * xgb_probs) + (self.weight_if * anomaly_scores)
        
    def tune_thresholds(self, xgb_probs: np.ndarray, anomaly_scores: np.ndarray, y_true: np.ndarray):
        """Finds optimal thresholds using a grid search over validation set to maximize F1-score."""
        logger.info("Fusing decision layers: Tuning hybrid logic thresholds on validation/test predictions...")
        
        best_f1 = 0.0
        best_xgb_t = self.xgb_threshold
        best_if_t = self.if_threshold
        best_comb_t = self.combined_threshold
        
        # Test values for OR strategy
        xgb_range = np.linspace(0.1, 0.8, 15)
        if_range = np.linspace(0.4, 0.9, 15)
        
        for xgb_t in xgb_range:
            for if_t in if_range:
                # Evaluate OR
                preds_or = (xgb_probs >= xgb_t) | (anomaly_scores >= if_t)
                f1 = f1_score(y_true, preds_or, zero_division=0)
                rec = recall_score(y_true, preds_or, zero_division=0)
                
                # We prioritize F1, but ensure we maintain recall above 70% if possible
                if f1 > best_f1 and rec >= 0.70:
                    best_f1 = f1
                    best_xgb_t = xgb_t
                    best_if_t = if_t
                    
        # If we failed to find any threshold satisfying recall >= 0.7, take overall best F1
        if best_f1 == 0.0:
            for xgb_t in xgb_range:
                for if_t in if_range:
                    preds_or = (xgb_probs >= xgb_t) | (anomaly_scores >= if_t)
                    f1 = f1_score(y_true, preds_or, zero_division=0)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_xgb_t = xgb_t
                        best_if_t = if_t
                        
        logger.info("Hybrid Threshold Tuning Results (OR Strategy):")
        logger.info("Optimal XGB Threshold: %.4f", best_xgb_t)
        logger.info("Optimal Isolation Forest Threshold: %.4f", best_if_t)
        
        # Update settings
        self.xgb_threshold = float(best_xgb_t)
        self.if_threshold = float(best_if_t)
        
        # Tune weighted threshold as well
        best_weighted_f1 = 0.0
        combined_scores = (self.weight_xgb * xgb_probs) + (self.weight_if * anomaly_scores)
        comb_range = np.linspace(0.2, 0.8, 30)
        
        for comb_t in comb_range:
            preds_w = (combined_scores >= comb_t)
            f1 = f1_score(y_true, preds_w, zero_division=0)
            rec = recall_score(y_true, preds_w, zero_division=0)
            if f1 > best_weighted_f1 and rec >= 0.70:
                best_weighted_f1 = f1
                best_comb_t = comb_t
                
        if best_weighted_f1 == 0.0:
            for comb_t in comb_range:
                preds_w = (combined_scores >= comb_t)
                f1 = f1_score(y_true, preds_w, zero_division=0)
                if f1 > best_weighted_f1:
                    best_weighted_f1 = f1
                    best_comb_t = comb_t
                    
        self.combined_threshold = float(best_comb_t)
        logger.info("Optimal Weighted Score Threshold: %.4f", self.combined_threshold)
        
        # Save tuned hybrid decision params
        params_path = config.TRAINED_MODELS_DIR / "hybrid_logic_params.joblib"
        utils.save_artifact({
            "strategy": self.strategy,
            "xgb_threshold": self.xgb_threshold,
            "if_threshold": self.if_threshold,
            "weight_xgb": self.weight_xgb,
            "weight_if": self.weight_if,
            "combined_threshold": self.combined_threshold
        }, params_path)
        
    def load_params(self):
        """Load tuned parameters from disk."""
        params_path = config.TRAINED_MODELS_DIR / "hybrid_logic_params.joblib"
        params = utils.load_artifact(params_path)
        self.strategy = params["strategy"]
        self.xgb_threshold = params["xgb_threshold"]
        self.if_threshold = params["if_threshold"]
        self.weight_xgb = params["weight_xgb"]
        self.weight_if = params["weight_if"]
        self.combined_threshold = params["combined_threshold"]
        logger.info("Hybrid Logic parameters loaded: %s", params)
