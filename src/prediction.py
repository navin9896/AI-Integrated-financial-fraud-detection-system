import pandas as pd
import numpy as np
import logging
from pathlib import Path
from src import config
from src import utils
from src.preprocessing import PreprocessingPipeline
from src.feature_engineering import FeatureEngineer
from src.xgboost_model import SupervisedFraudModel
from src.anomaly_detection import AnomalyFraudModel
from src.hybrid_logic import HybridDecisionLogic
from src.explainability import FraudExplainer

logger = logging.getLogger(__name__)

class FraudPredictionPipeline:
    """Production prediction pipeline that handles raw inputs and outputs hybrid classifications."""
    
    def __init__(self):
        self.preprocessor = PreprocessingPipeline(is_training=False)
        self.feature_engineer = FeatureEngineer(is_training=False)
        self.xgb_model = SupervisedFraudModel()
        self.anomaly_model = AnomalyFraudModel()
        self.hybrid_logic = HybridDecisionLogic()
        self.explainer = None
        
        # Flag to track if all modules are loaded
        self.loaded = False
        
    def load_pipeline(self):
        """Pre-load all serialized models and encoders to memory."""
        if self.loaded:
            return
            
        logger.info("Initializing inference pipeline - Loading serialized components...")
        self.preprocessor.load_pipeline()
        # FeatureEngineer loads statistics on demand, but we can verify it exists
        self.feature_engineer.stats = utils.load_artifact(config.SAVED_ENCODERS_DIR / "feature_stats.joblib")
        
        # Load models
        self.xgb_model.model = utils.load_artifact(config.TRAINED_MODELS_DIR / "xgboost_model.joblib")
        
        anomaly_state = utils.load_artifact(config.TRAINED_MODELS_DIR / "isolation_forest.joblib")
        self.anomaly_model.model = anomaly_state["model"]
        self.anomaly_model.min_decision = anomaly_state["min_decision"]
        self.anomaly_model.max_decision = anomaly_state["max_decision"]
        
        # Load hybrid settings
        self.hybrid_logic.load_params()
        
        # Initialize SHAP explainer
        self.explainer = FraudExplainer(self.xgb_model.model)
        
        self.loaded = True
        logger.info("Prediction pipeline loaded successfully.")
        
    def predict_single(self, transaction: dict) -> dict:
        """Inference for a single transaction input (passed as dictionary).
        
        Args:
            transaction: Dictionary with feature names as keys (e.g. amount, category...)
            
        Returns:
            Dictionary containing prediction labels, confidence, and individual model scores.
        """
        # Ensure model components are loaded
        self.load_pipeline()
        
        # Convert dictionary to single-row DataFrame
        df_raw = pd.DataFrame([transaction])
        
        # Keep original values for explanation / debugging
        df_original = df_raw.copy()
        
        # 1. Apply Feature Engineering
        df_feats = self.feature_engineer.transform(df_raw)
        
        # Save a copy of the engineered features before scaling (for SHAP explainability)
        # SHAP explainability is much more readable when features are in their raw engineered scale
        df_engineered_unscaled = df_feats.copy()
        
        # 2. Preprocess (Scale numeric, encode categories)
        df_preprocessed = self.preprocessor.transform(df_feats)
        
        # 3. Model Scoring
        xgb_prob = float(self.xgb_model.predict_proba(df_preprocessed)[0])
        anomaly_score = float(self.anomaly_model.predict_anomaly_score(df_preprocessed)[0])
        
        # 4. Hybrid classification decision
        is_fraud = int(self.hybrid_logic.predict(np.array([xgb_prob]), np.array([anomaly_score]))[0])
        combined_score = float(self.hybrid_logic.get_combined_score(np.array([xgb_prob]), np.array([anomaly_score]))[0])
        
        # 5. Define risk level and confidence text
        risk_level = "LOW RISK"
        if is_fraud == 1:
            if combined_score > 0.75:
                risk_level = "CRITICAL / HIGH RISK"
            else:
                risk_level = "SUSPICIOUS / MEDIUM RISK"
        else:
            if combined_score > 0.35:
                risk_level = "ELEVATED RISK"
                
        # Confidence estimation based on classification agreement
        if is_fraud == 1 and xgb_prob > 0.5 and anomaly_score > 0.5:
            confidence = "High (Both models agree)"
        elif is_fraud == 0 and xgb_prob <= 0.3 and anomaly_score <= 0.3:
            confidence = "High (Both models agree)"
        else:
            confidence = "Moderate (Discrepant model signatures)"
            
        result = {
            "prediction": "FRAUDULENT" if is_fraud == 1 else "LEGITIMATE",
            "is_fraud_flag": is_fraud,
            "xgb_fraud_probability": xgb_prob,
            "anomaly_score": anomaly_score,
            "combined_risk_score": combined_score,
            "risk_level": risk_level,
            "prediction_confidence": confidence,
            # Pass unscaled engineered df for SHAP plots
            "engineered_features": df_engineered_unscaled
        }
        
        return result
        
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Inference for a batch of transactions.
        
        Args:
            df: DataFrame of raw transactions.
            
        Returns:
            DataFrame with predictions and scores appended.
        """
        self.load_pipeline()
        
        df_out = df.copy()
        
        # 1. Feature Engineering
        df_feats = self.feature_engineer.transform(df)
        
        # 2. Preprocess
        df_preprocessed = self.preprocessor.transform(df_feats)
        
        # 3. Score
        xgb_probs = self.xgb_model.predict_proba(df_preprocessed)
        anomaly_scores = self.anomaly_model.predict_anomaly_score(df_preprocessed)
        
        # 4. Fusion Logic
        preds = self.hybrid_logic.predict(xgb_probs, anomaly_scores)
        combined_scores = self.hybrid_logic.get_combined_score(xgb_probs, anomaly_scores)
        
        # 5. Append results
        df_out["xgb_fraud_probability"] = xgb_probs
        df_out["anomaly_score"] = anomaly_scores
        df_out["combined_risk_score"] = combined_scores
        df_out["predicted_label"] = preds
        df_out["prediction_text"] = np.where(preds == 1, "FRAUDULENT", "LEGITIMATE")
        
        return df_out
