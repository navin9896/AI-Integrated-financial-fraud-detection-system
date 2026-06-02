import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path
from src import config
from src import utils

logger = logging.getLogger(__name__)

class PreprocessingPipeline:
    """Handles data preprocessing, cleaning, scaling, and categorical encoding."""
    
    def __init__(self, is_training: bool = True):
        self.is_training = is_training
        self.encoders = {}
        self.scaler = None
        self.imputers = {} # store medians and modes for inference
        
    def fit_transform(self, df: pd.DataFrame) -> tuple:
        """Clean, engineer imputations, fit encoders/scalers, and transform.
        
        Returns:
            Splits (X_train, X_test, y_train, y_test)
        """
        logger.info("Initializing preprocessing pipeline (Fitting & Transforming)...")
        
        # 1. Clean duplicates
        df = self._remove_duplicates(df)
        
        # 2. Extract targets
        if config.TARGET_COLUMN in df.columns:
            y = df[config.TARGET_COLUMN].values
            X = df.drop(columns=[config.TARGET_COLUMN])
        else:
            y = None
            X = df.copy()
            
        # Drop ID / Non-feature columns (none in creditcard.csv, but handled safely)
        id_cols = [col for col in ["transaction_id"] if col in X.columns]
        if id_cols:
            X = X.drop(columns=id_cols)
            logger.info("Dropped ID columns: %s", id_cols)
            
        # Parse timestamp column only if it is configured and present as a string
        if config.TIMESTAMP_COLUMN and config.TIMESTAMP_COLUMN in X.columns:
            X[config.TIMESTAMP_COLUMN] = pd.to_datetime(X[config.TIMESTAMP_COLUMN])
            
        # 3. Fit & Fill missing values
        X = self._fit_fill_missing(X)
        
        # 4. Outlier Capping
        X = self._handle_outliers(X)
        
        # 5. Fit & Encode categorical columns
        X = self._fit_encode_categorical(X)
        
        # 6. Fit & Scale numerical columns
        X = self._fit_scale_numerical(X)
        
        # Save pipeline components
        self.save_pipeline()
        
        if y is not None:
            # Split train and test
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
            )
            logger.info("Split dataset into Train (%d samples) and Test (%d samples)", len(X_train), len(X_test))
            return X_train, X_test, y_train, y_test
        else:
            return X, None, None, None
            
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply pre-fitted encoders/scalers to new inference data."""
        if not self.encoders or not self.scaler:
            self.load_pipeline()
            
        X = df.copy()
        
        # Drop non-feature columns
        id_cols = [col for col in ["transaction_id", config.TARGET_COLUMN] if col in X.columns]
        if id_cols:
            X = X.drop(columns=id_cols)
            
        if config.TIMESTAMP_COLUMN in X.columns:
            X[config.TIMESTAMP_COLUMN] = pd.to_datetime(X[config.TIMESTAMP_COLUMN])
            
        # Fill missing values
        X = self._transform_fill_missing(X)
        
        # Handle outliers
        X = self._handle_outliers(X)
        
        # Encode categorical
        X = self._transform_encode_categorical(X)
        
        # Scale numerical
        X = self._transform_scale_numerical(X)
        
        return X
        
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicates and log rows dropped."""
        initial_rows = len(df)
        df_clean = df.drop_duplicates()
        dropped = initial_rows - len(df_clean)
        if dropped > 0:
            logger.info("Data Cleaning: Removed %d duplicate rows.", dropped)
        return df_clean
        
    def _fit_fill_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute training medians (numeric) and modes (categorical) for imputation."""
        df_imputed = df.copy()
        
        # Determine numerical and categorical columns present
        num_cols = [c for c in config.NUMERICAL_COLUMNS if c in df.columns]
        cat_cols = [c for c in config.CATEGORICAL_COLUMNS if c in df.columns]
        
        # Handle numeric
        for col in num_cols:
            median_val = float(df[col].median()) if not df[col].isnull().all() else 0.0
            self.imputers[col] = median_val
            df_imputed[col] = df_imputed[col].fillna(median_val)
            
        # Handle categorical
        for col in cat_cols:
            if not df[col].isnull().all():
                mode_val = str(df[col].mode()[0])
            else:
                mode_val = "UNKNOWN"
            self.imputers[col] = mode_val
            df_imputed[col] = df_imputed[col].fillna(mode_val)
            
        logger.info("Imputer parameters fitted successfully.")
        return df_imputed
        
    def _transform_fill_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values using fitted parameters."""
        df_imputed = df.copy()
        for col, fill_val in self.imputers.items():
            if col in df_imputed.columns:
                df_imputed[col] = df_imputed[col].fillna(fill_val)
        return df_imputed
        
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cap extreme numerical values to 99.9th percentile to restrict outliers."""
        df_capped = df.copy()
        num_cols = [c for c in config.NUMERICAL_COLUMNS if c in df.columns]
        for col in num_cols:
            # Let's restrict capping to training or preset bounds. We cap at 99.9th percentile.
            cap_limit = df_capped[col].quantile(0.999)
            if pd.notnull(cap_limit):
                df_capped[col] = np.where(df_capped[col] > cap_limit, cap_limit, df_capped[col])
        return df_capped
        
    def _fit_encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform LabelEncoder for categorical variables.
        NOTE: creditcard.csv has NO categorical columns — this is a no-op.
        """
        df_encoded = df.copy()
        cat_cols = [c for c in config.CATEGORICAL_COLUMNS if c in df.columns]
        
        if not cat_cols:
            logger.info("No categorical columns to encode (creditcard.csv is purely numerical).")
            return df_encoded
        
        for col in cat_cols:
            le = LabelEncoder()
            vals = df[col].astype(str).tolist()
            le.fit(vals)
            self.encoders[col] = le
            df_encoded[col] = le.transform(vals)
            
        logger.info("Categorical LabelEncoders fitted successfully for: %s", cat_cols)
        return df_encoded
        
    def _transform_encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform categorical variables using saved LabelEncoder.
        NOTE: creditcard.csv has NO categorical columns — this is a no-op.
        """
        df_encoded = df.copy()
        if not self.encoders:
            return df_encoded
        for col, le in self.encoders.items():
            if col in df_encoded.columns:
                vals = df_encoded[col].astype(str).tolist()
                le_classes = set(le.classes_)
                processed_vals = [val if val in le_classes else le.classes_[0] for val in vals]
                df_encoded[col] = le.transform(processed_vals)
        return df_encoded
        
    def _fit_scale_numerical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and scale numerical columns using StandardScaler."""
        df_scaled = df.copy()
        num_cols = [c for c in config.NUMERICAL_COLUMNS if c in df.columns]
        
        if num_cols:
            self.scaler = StandardScaler()
            df_scaled[num_cols] = self.scaler.fit_transform(df[num_cols])
            logger.info("StandardScaler fitted successfully for numerical columns: %s", num_cols)
        return df_scaled
        
    def _transform_scale_numerical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numerical columns with standard scaler."""
        df_scaled = df.copy()
        num_cols = [c for c in config.NUMERICAL_COLUMNS if c in df.columns]
        
        if num_cols and self.scaler:
            df_scaled[num_cols] = self.scaler.transform(df[num_cols])
        return df_scaled
        
    def save_pipeline(self):
        """Save fitted imputers, encoders, and scaler to disk."""
        utils.save_artifact(self.imputers, config.SAVED_ENCODERS_DIR / "imputers.joblib")
        utils.save_artifact(self.scaler, config.SAVED_ENCODERS_DIR / "scaler.joblib")
        utils.save_artifact(self.encoders, config.SAVED_ENCODERS_DIR / "encoders.joblib")
        logger.info("Preprocessing pipeline state successfully serialized.")
        
    def load_pipeline(self):
        """Load encoders, scaler, and imputers from disk."""
        self.imputers = utils.load_artifact(config.SAVED_ENCODERS_DIR / "imputers.joblib")
        self.scaler = utils.load_artifact(config.SAVED_ENCODERS_DIR / "scaler.joblib")
        self.encoders = utils.load_artifact(config.SAVED_ENCODERS_DIR / "encoders.joblib")
        logger.info("Preprocessing pipeline state successfully deserialized.")
