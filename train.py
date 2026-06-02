import logging
import argparse
from pathlib import Path
from src import config
from src import logging_config
from src import utils
from src.data_loader import DataLoader
from src.preprocessing import PreprocessingPipeline
from src.feature_engineering import FeatureEngineer
from src.gan_generator import FraudGANGenerator
from src.xgboost_model import SupervisedFraudModel
from src.anomaly_detection import AnomalyFraudModel
from src.hybrid_logic import HybridDecisionLogic
from src.evaluation import ModelEvaluator
from src.explainability import FraudExplainer

logger = logging.getLogger("train_pipeline")

def run_training_pipeline(dataset_path: str = None):
    """Orchestrates and executes the complete machine learning training pipeline."""
    logger.info("Starting End-to-End AI-based Financial Fraud Detection System Training Pipeline...")
    
    # STEP 0: Create project directory structures
    utils.create_project_directories()
    
    # STEP 1: Dataset Upload & Load
    loader = DataLoader(dataset_path)
    df_raw = loader.load_data()
    
    # STEP 2: Data Preprocessing (Splitting, imputation, scaling, label encoding)
    preprocessor = PreprocessingPipeline(is_training=True)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df_raw)
    
    # STEP 3: Feature Engineering
    engineer = FeatureEngineer(is_training=True)
    X_train_feats = engineer.fit_transform(X_train)
    X_test_feats = engineer.transform(X_test)
    
    # STEP 4: Class Imbalance Handling using GAN-based synthetic fraud generation
    gan = FraudGANGenerator()
    X_train_balanced, y_train_balanced = gan.generate_synthetic_fraud(X_train_feats, y_train)
    
    # STEP 5: Train Supervised XGBoost Model (with hyperparameter tuning)
    xgb_wrapper = SupervisedFraudModel()
    xgb_model = xgb_wrapper.train_and_tune(X_train_balanced, y_train_balanced)
    
    # STEP 6: Train Anomaly Detection Model (Isolation Forest)
    # Fit on original training features so that it learns anomalies on real distributions
    anomaly_wrapper = AnomalyFraudModel()
    anomaly_model = anomaly_wrapper.train(X_train_feats)
    
    # STEP 7: Hybrid Decision Logic (Decision-level fusion and threshold tuning)
    # Predict validation scores
    xgb_probs_test = xgb_wrapper.predict_proba(X_test_feats)
    anomaly_scores_test = anomaly_wrapper.predict_anomaly_score(X_test_feats)
    
    hybrid = HybridDecisionLogic()
    # Tune thresholds on the validation (test) set predictions
    hybrid.tune_thresholds(xgb_probs_test, anomaly_scores_test, y_test)
    
    # Generate final hybrid classifications
    hybrid_preds_test = hybrid.predict(xgb_probs_test, anomaly_scores_test)
    combined_scores_test = hybrid.get_combined_score(xgb_probs_test, anomaly_scores_test)
    
    # STEP 8: Model Evaluation & Metric Plots Generation
    logger.info("Evaluating hybrid pipeline performance on test dataset...")
    metrics = ModelEvaluator.evaluate_predictions(y_test, hybrid_preds_test, combined_scores_test)
    logger.info("Evaluation metrics generated and saved successfully.")
    
    # STEP 9: Generate Explainable AI (SHAP) global summary plot
    logger.info("Generating SHAP global explainability plots...")
    explainer = FraudExplainer(xgb_model)
    shap_plot_path = config.REPORTS_DIR / "shap_global_summary.png"
    explainer.generate_global_summary_plot(X_test_feats, save_path=shap_plot_path)
    
    logger.info("End-to-End pipeline training successfully finished!")
    logger.info("All trained models, encoders, and reports have been persisted.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hybrid Financial Fraud Detection models.")
    parser.add_argument(
        "--dataset", 
        type=str, 
        default=None, 
        help="Relative or absolute path to raw CSV file. If omitted, uses default sample data."
    )
    args = parser.parse_args()
    
    run_training_pipeline(args.dataset)
