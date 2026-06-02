import xgboost as xgb
import numpy as np
import pandas as pd
import logging
from sklearn.model_selection import RandomizedSearchCV
from src import config
from src import utils

logger = logging.getLogger(__name__)

class SupervisedFraudModel:
    """Supervised XGBoost Classifier for fraud detection."""
    
    def __init__(self):
        self.model = None
        
    def train_and_tune(self, X_train: pd.DataFrame, y_train: np.ndarray) -> xgb.XGBClassifier:
        """Grid/Randomized Search for hyperparameter tuning on the balanced training data."""
        logger.info("Initializing supervised training (XGBoost Classifier)...")
        
        # Base XGBoost model
        base_xgb = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=config.RANDOM_STATE,
            use_label_encoder=False
        )
        
        logger.info("Configuring RandomizedSearchCV with param grid...")
        # Tune using RandomizedSearchCV to keep execution fast and stable
        random_search = RandomizedSearchCV(
            estimator=base_xgb,
            param_distributions=config.XGB_PARAM_GRID,
            n_iter=10,
            scoring="average_precision", # optimizes for PR-AUC (Recall/Precision balance)
            cv=3,
            verbose=1,
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )
        
        logger.info("Running hyperparameter tuning on balanced training set. This might take a few moments...")
        random_search.fit(X_train, y_train)
        
        self.model = random_search.best_estimator_
        logger.info("XGBoost tuning completed.")
        logger.info("Best Parameters found: %s", random_search.best_params_)
        logger.info("Best CV Average Precision (PR-AUC) score: %.4f", random_search.best_score_)
        
        # Save best model
        model_path = config.TRAINED_MODELS_DIR / "xgboost_model.joblib"
        utils.save_artifact(self.model, model_path)
        
        return self.model
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Generate fraud probabilities.
        
        Returns:
            1D array of fraud probabilities.
        """
        if self.model is None:
            model_path = config.TRAINED_MODELS_DIR / "xgboost_model.joblib"
            logger.info("Loading pre-trained XGBoost model from %s", model_path)
            self.model = utils.load_artifact(model_path)
            
        probs = self.model.predict_proba(X)[:, 1]
        return probs
        
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Generate binary labels based on threshold."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)
