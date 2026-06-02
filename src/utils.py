import joblib
import logging
import os
from pathlib import Path
from src import config

logger = logging.getLogger(__name__)

def create_project_directories():
    """Create all required directories if they don't exist."""
    directories = [
        config.DATA_DIR,
        config.RAW_DATA_DIR,
        config.PROCESSED_DATA_DIR,
        config.SYNTHETIC_DATA_DIR,
        config.MODELS_DIR,
        config.TRAINED_MODELS_DIR,
        config.SAVED_ENCODERS_DIR,
        config.REPORTS_DIR
    ]
    
    for directory in directories:
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            logger.info("Created directory: %s", directory)

def save_artifact(artifact, filepath):
    """Serialize and save an object (model, scaler, encoder) to disk."""
    filepath = Path(filepath)
    # Ensure parent dir exists
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        joblib.dump(artifact, filepath)
        logger.info("Artifact saved successfully to %s", filepath)
    except Exception as e:
        logger.error("Failed to save artifact to %s. Error: %s", filepath, str(e))
        raise e

def load_artifact(filepath):
    """Deserialize and load an object from disk."""
    filepath = Path(filepath)
    if not filepath.exists():
        logger.error("Artifact file not found: %s", filepath)
        raise FileNotFoundError(f"Artifact file not found: {filepath}")
        
    try:
        artifact = joblib.load(filepath)
        logger.info("Artifact loaded successfully from %s", filepath)
        return artifact
    except Exception as e:
        logger.error("Failed to load artifact from %s. Error: %s", filepath, str(e))
        raise e
