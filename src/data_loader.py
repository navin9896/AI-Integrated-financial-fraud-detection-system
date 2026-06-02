import pandas as pd
import numpy as np
import logging
from pathlib import Path
from src import config

logger = logging.getLogger(__name__)

class DataLoader:
    """Class to handle loading, validating, and profiling input transaction datasets."""
    
    def __init__(self, file_path: str = None):
        """Initialize DataLoader.
        
        Args:
            file_path: Relative or absolute path to the CSV file. If None, uses DEFAULT_DATA_PATH.
        """
        if file_path:
            self.file_path = Path(file_path)
        else:
            self.file_path = config.DEFAULT_DATA_PATH
            
    def load_data(self) -> pd.DataFrame:
        """Load and return dataset, or raise error if validation fails."""
        logger.info("Starting dataset loading sequence for: %s", self.file_path)
        
        # 1. Path & Existence Check
        if not self.file_path.exists():
            err_msg = f"Dataset path does not exist: {self.file_path.resolve()}"
            logger.error(err_msg)
            raise FileNotFoundError(err_msg)
            
        if self.file_path.suffix.lower() != ".csv":
            err_msg = f"Only CSV files are supported. Received file: {self.file_path.name}"
            logger.error(err_msg)
            raise ValueError(err_msg)
            
        try:
            # Load CSV
            df = pd.read_csv(self.file_path)
            logger.info("Successfully loaded CSV dataset. Shape: %s (Rows: %d, Columns: %d)", 
                        df.shape, len(df), len(df.columns))
        except Exception as e:
            logger.error("Failed to read CSV. Exception: %s", str(e))
            raise e
            
        # 2. Structural & Column Validation
        self._validate_structure(df)
        
        # 3. Profiling & Reports
        self._generate_missing_value_report(df)
        self._generate_class_report(df)
        
        return df
        
    def _validate_structure(self, df: pd.DataFrame):
        """Validate if the dataset structure contains critical columns."""
        cols = set(df.columns)
        
        # Check target column
        if config.TARGET_COLUMN not in cols:
            logger.warning("Target column '%s' not found in dataset. This is expected only for inference.", 
                           config.TARGET_COLUMN)
        
        # Warning for missing expected features
        expected_numerical = set(config.NUMERICAL_COLUMNS)
        expected_categorical = set(config.CATEGORICAL_COLUMNS)
        
        missing_num = expected_numerical - cols
        missing_cat = expected_categorical - cols
        
        if missing_num:
            logger.warning("Missing some configured numerical columns: %s. Using matching existing fields.", missing_num)
        if missing_cat:
            logger.warning("Missing some configured categorical columns: %s. Using matching existing fields.", missing_cat)
            
        # Basic record checks
        if len(df) == 0:
            err_msg = "Loaded dataset contains zero records."
            logger.error(err_msg)
            raise ValueError(err_msg)
            
    def _generate_missing_value_report(self, df: pd.DataFrame):
        """Profile and log missing values report."""
        missing_counts = df.isnull().sum()
        missing_pcts = (df.isnull().sum() / len(df)) * 100
        
        missing_df = pd.DataFrame({
            "Missing Count": missing_counts,
            "Percentage (%)": missing_pcts
        })
        # Filter where missing > 0
        missing_df = missing_df[missing_df["Missing Count"] > 0]
        
        if len(missing_df) > 0:
            logger.warning("Missing Value Profile Detects Null Values:\n%s", missing_df.to_string())
        else:
            logger.info("Data Validation: No missing values detected in the raw dataset.")
            
    def _generate_class_report(self, df: pd.DataFrame):
        """Log target class distribution and handle imbalance checks."""
        if config.TARGET_COLUMN not in df.columns:
            logger.info("Target class distribution report skipped: target column not present.")
            return
            
        class_counts = df[config.TARGET_COLUMN].value_counts()
        class_pcts = df[config.TARGET_COLUMN].value_counts(normalize=True) * 100
        
        report_str = "\n" + "="*40 + "\nCLASS IMBALANCE REPORT\n" + "="*40 + "\n"
        for label, count in class_counts.items():
            pct = class_pcts[label]
            status = "Fraudulent (Minority)" if label == 1 else "Legitimate (Majority)"
            report_str += f"Class {label} ({status}): Count={count}, Percentage={pct:.4f}%\n"
            
        # Calculate imbalance ratio
        minority_count = class_counts.get(1, 0)
        majority_count = class_counts.get(0, 1) # avoid div by zero
        ratio = minority_count / (minority_count + majority_count)
        
        report_str += f"Imbalance Ratio: {ratio:.4f}\n"
        if ratio < 0.05:
            report_str += "Status: HIGHLY IMBALANCED DATASET (requires GAN/SMOTE balancing)\n"
        elif ratio < 0.2:
            report_str += "Status: Moderately imbalanced dataset.\n"
        else:
            report_str += "Status: Balanced or near-balanced dataset.\n"
        report_str += "="*40
        
        logger.info(report_str)
