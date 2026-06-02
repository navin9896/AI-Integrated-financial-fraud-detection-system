import pandas as pd
import numpy as np
import logging
from src import config
from src import utils

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Extracts behavior, time, statistical, and risk-based features from transactions."""
    
    def __init__(self, is_training: bool = True):
        self.is_training = is_training
        self.stats = {} # store historical averages, standard deviations, and risk profiles
        
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit feature stats (e.g., mean amounts, category risk) and transform the training dataset."""
        logger.info("Initializing Feature Engineering (Fitting & Transforming)...")
        df_feats = df.copy()
        
        # 1. Base statistics
        self.stats["global_mean_amount"] = float(df_feats["amount"].mean())
        self.stats["global_std_amount"] = float(df_feats["amount"].std()) if df_feats["amount"].std() > 0 else 1.0
        
        # Category-based average amounts
        if "category" in df_feats.columns:
            self.stats["category_mean_amount"] = df_feats.groupby("category")["amount"].mean().to_dict()
            
        # Target Encoding/Risk Scores for categorical variables (if Target column exists)
        if config.TARGET_COLUMN in df_feats.columns:
            for col in config.CATEGORICAL_COLUMNS:
                if col in df_feats.columns:
                    # Calculate fraud probability per category value
                    risk_dict = df_feats.groupby(col)[config.TARGET_COLUMN].mean().to_dict()
                    self.stats[f"{col}_fraud_risk"] = risk_dict
                    
        # 2. Extract engineered features
        df_feats = self._extract_features(df_feats)
        
        # Save feature engineer state
        utils.save_artifact(self.stats, config.SAVED_ENCODERS_DIR / "feature_stats.joblib")
        logger.info("Feature engineering statistics successfully saved to disk.")
        return df_feats
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply pre-computed statistics to new incoming transaction records."""
        if not self.stats:
            self.stats = utils.load_artifact(config.SAVED_ENCODERS_DIR / "feature_stats.joblib")
            
        df_feats = df.copy()
        df_feats = self._extract_features(df_feats)
        return df_feats
        
    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Inner helper to create features for both fit_transform and transform."""
        df_out = df.copy()
        
        # 1. Time-Based Features (if timestamp exists)
        if config.TIMESTAMP_COLUMN in df_out.columns:
            ts_series = pd.to_datetime(df_out[config.TIMESTAMP_COLUMN])
            df_out["hour"] = ts_series.dt.hour
            df_out["day_of_week"] = ts_series.dt.dayofweek
            df_out["is_night"] = ((ts_series.dt.hour >= 22) | (ts_series.dt.hour <= 5)).astype(int)
            df_out["is_weekend"] = ts_series.dt.dayofweek.isin([5, 6]).astype(int)
            # Remove timestamp column as raw input for models
            df_out = df_out.drop(columns=[config.TIMESTAMP_COLUMN])
            
        # 2. Financial Balance & Mismatch Features
        if "amount" in df_out.columns and "old_balance" in df_out.columns:
            df_out["amount_to_balance_ratio"] = df_out["amount"] / (df_out["old_balance"] + 1e-5)
            
        if "amount" in df_out.columns and "old_balance" in df_out.columns and "new_balance" in df_out.columns:
            # Under normal ledger, new_balance = old_balance - amount.
            # Mismatch signals ledger discrepancy (frequent in fraud).
            expected_new = df_out["old_balance"] - df_out["amount"]
            df_out["balance_mismatch"] = df_out["new_balance"] - expected_new
            
        # 3. Statistical Transaction Deviances
        if "amount" in df_out.columns:
            global_mean = self.stats.get("global_mean_amount", 50.0)
            global_std = self.stats.get("global_std_amount", 20.0)
            df_out["amount_deviation_global"] = (df_out["amount"] - global_mean) / global_std
            
            # Category-based deviances
            if "category" in df_out.columns:
                cat_means = self.stats.get("category_mean_amount", {})
                df_out["amount_to_category_mean_ratio"] = df_out.apply(
                    lambda row: row["amount"] / (cat_means.get(row["category"], global_mean) + 1e-5),
                    axis=1
                )
                
        # 4. Behavioral Risk Score mapping
        for col in config.CATEGORICAL_COLUMNS:
            if col in df_out.columns:
                risk_map = self.stats.get(f"{col}_fraud_risk", {})
                # Fill missing/unseen categorical levels with median risk
                default_risk = np.median(list(risk_map.values())) if risk_map else 0.015
                df_out[f"{col}_fraud_risk_score"] = df_out[col].map(risk_map).fillna(default_risk)
                
        # 5. Frequency/Velocity features
        # If running on a dataframe stream, calculate device occurrence velocity
        # (Otherwise defaults to 1 for standalone manual clicks)
        if "device_id" in df_out.columns:
            # Dummy representation of transaction velocity (e.g. standard simulation)
            # For dataframes, we count how many times this device occurs.
            device_counts = df_out["device_id"].value_counts().to_dict()
            df_out["device_transaction_frequency"] = df_out["device_id"].map(device_counts).fillna(1)
        else:
            df_out["device_transaction_frequency"] = 1
            
        logger.info("Feature engineering columns completed. Count of columns: %d", df_out.shape[1])
        return df_out
