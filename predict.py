import argparse
import json
import pandas as pd
import logging
from pathlib import Path
from src import logging_config
from src.prediction import FraudPredictionPipeline

logger = logging.getLogger("predict_cli")

def run_prediction():
    parser = argparse.ArgumentParser(description="Run inference using the Hybrid Fraud Detection System.")
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--file", 
        type=str, 
        help="Path to a CSV file containing transactions for batch prediction."
    )
    group.add_argument(
        "--transaction", 
        type=str, 
        help="JSON string representing a single transaction object. e.g. '{\"amount\": 350.0, \"category\": \"travel\", \"merchant\": \"Merchant_A\", \"card_present\": 0, \"distance_from_home\": 120.0, \"old_balance\": 1000.0, \"new_balance\": 650.0, \"device_id\": \"Device_1\"}'"
    )
    
    parser.add_argument(
        "--output", 
        type=str, 
        default="reports/predictions_output.csv", 
        help="Output CSV path for batch predictions (default: reports/predictions_output.csv)"
    )
    
    args = parser.parse_args()
    
    # Initialize prediction pipeline
    pipeline = FraudPredictionPipeline()
    pipeline.load_pipeline()
    
    if args.transaction:
        try:
            tx_dict = json.loads(args.transaction)
            logger.info("Parsed transaction input successfully: %s", tx_dict)
            
            result = pipeline.predict_single(tx_dict)
            
            print("\n" + "="*45)
            print("SINGLE TRANSACTION PREDICTION RESULT")
            print("="*45)
            print(f"Prediction:          {result['prediction']}")
            print(f"Risk Level:          {result['risk_level']}")
            print(f"Supervised Prob:     {result['xgb_fraud_probability']:.4f}")
            print(f"Anomaly Score:       {result['anomaly_score']:.4f}")
            print(f"Combined Score:      {result['combined_risk_score']:.4f}")
            print(f"Confidence:          {result['prediction_confidence']}")
            print("="*45 + "\n")
            
        except json.JSONDecodeError as e:
            logger.error("Failed to parse JSON string. Ensure it is valid JSON. Error: %s", str(e))
        except Exception as e:
            logger.error("Error during prediction: %s", str(e))
            
    elif args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            logger.error("Input file not found: %s", file_path)
            return
            
        try:
            logger.info("Loading batch transactions from: %s", file_path)
            df = pd.read_csv(file_path)
            
            # Predict
            df_preds = pipeline.predict_batch(df)
            
            # Save output
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df_preds.to_csv(out_path, index=False)
            
            logger.info("Batch prediction complete. Appended predictions and saved to %s", out_path)
            
            # Print brief stats
            fraud_count = (df_preds["predicted_label"] == 1).sum()
            print(f"\nBatch processing finished: {len(df_preds)} transactions processed.")
            print(f"Fraudulent alerts flagged: {fraud_count} ({(fraud_count/len(df_preds))*100:.2f}%)")
            print(f"Results written to: {out_path.resolve()}\n")
            
        except Exception as e:
            logger.error("Error during batch prediction: %s", str(e))

if __name__ == "__main__":
    run_prediction()
