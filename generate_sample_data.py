import pandas as pd
import numpy as np
import os
from pathlib import Path

def generate_data(n_samples=5000, fraud_ratio=0.015, random_state=42):
    np.random.seed(random_state)
    
    # Generate Transaction IDs
    tx_ids = [f"TX{i:06d}" for i in range(n_samples)]
    
    # Generate Timestamps over a 30 day period
    base_time = pd.Timestamp("2026-05-01")
    time_offsets = np.random.uniform(0, 30 * 24 * 3600, n_samples)
    timestamps = [base_time + pd.Timedelta(seconds=offset) for offset in time_offsets]
    
    # Categorical and numerical pools
    categories = ["shopping", "entertainment", "food", "travel", "utilities", "healthcare"]
    merchants = [f"Merchant_{chr(65 + i)}" for i in range(15)]
    devices = [f"Device_{i}" for i in range(10)]
    
    # Random categorical assignments
    cat_choices = np.random.choice(categories, n_samples)
    merch_choices = np.random.choice(merchants, n_samples)
    device_choices = np.random.choice(devices, n_samples)
    
    # Draw normal transaction values
    amounts = np.random.exponential(scale=50.0, size=n_samples) + 2.0
    distances = np.random.exponential(scale=10.0, size=n_samples) + 0.1
    card_present = np.random.choice([0, 1], size=n_samples, p=[0.3, 0.7])
    
    # Balances
    old_balances = np.random.exponential(scale=2000.0, size=n_samples) + 50.0
    new_balances = old_balances - amounts
    
    # Determine fraud labels (using deterministic rules + noise to make it learnable)
    is_fraud = np.zeros(n_samples, dtype=int)
    
    # Calculate how many frauds we need
    n_fraud = int(n_samples * fraud_ratio)
    
    # Create clear fraud signatures (heavy amounts, long distances, travel at night/online, device mismatch)
    fraud_candidates = []
    for i in range(n_samples):
        score = 0
        if amounts[i] > 200:
            score += 3
        if distances[i] > 80:
            score += 3
        if cat_choices[i] in ["travel", "shopping"] and amounts[i] > 150:
            score += 2
        if card_present[i] == 0:
            score += 1
        if score >= 4:
            fraud_candidates.append(i)
            
    # If not enough candidates, use random
    if len(fraud_candidates) < n_fraud:
        extra_needed = n_fraud - len(fraud_candidates)
        remaining = list(set(range(n_samples)) - set(fraud_candidates))
        fraud_candidates.extend(np.random.choice(remaining, extra_needed, replace=False))
        
    # Pick top candidates
    fraud_indices = np.random.choice(fraud_candidates, n_fraud, replace=False)
    is_fraud[fraud_indices] = 1
    
    # Modify actual fraud values to fit fraud profiles
    for i in fraud_indices:
        amounts[i] = np.random.uniform(250, 1500)
        distances[i] = np.random.uniform(50, 500)
        card_present[i] = np.random.choice([0, 1], p=[0.8, 0.2])  # online mostly
        if np.random.rand() > 0.5:
            cat_choices[i] = "travel"
        else:
            cat_choices[i] = "shopping"
        # balance updates
        new_balances[i] = max(0, old_balances[i] - amounts[i])
        
    df = pd.DataFrame({
        "transaction_id": tx_ids,
        "timestamp": timestamps,
        "amount": amounts,
        "category": cat_choices,
        "merchant": merch_choices,
        "card_present": card_present,
        "distance_from_home": distances,
        "old_balance": old_balances,
        "new_balance": new_balances,
        "device_id": device_choices,
        "is_fraud": is_fraud
    })
    
    # Sort by timestamp
    df = df.sort_values(by="timestamp").reset_index(drop=True)
    return df

if __name__ == "__main__":
    # Ensure directories exist
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/synthetic", exist_ok=True)
    os.makedirs("models/trained", exist_ok=True)
    os.makedirs("models/saved_encoders", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    
    output_path = Path("data/raw/sample_transactions.csv")
    print("Generating sample transactions...")
    df = generate_data(n_samples=5000)
    df.to_csv(output_path, index=False)
    print(f"Sample dataset generated successfully at {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Fraud distribution:\n{df['is_fraud'].value_counts(normalize=True)}")
