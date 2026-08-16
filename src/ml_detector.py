import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import IsolationForest

def train_and_infer_ml():
    print("--- Running Machine Learning Anomaly Detection (Phase 2) ---")
    df = pd.read_csv('data/daily_metrics.csv')
    
    # Features to use for ML
    features = ['row_count', 'null_rate', 'mean_transaction_val']
    
    # 1. Training Phase: Use Day 1 to 120
    train_df = df[df['day_index'] <= 120]
    X_train = train_df[features].values
    
    print("Training Isolation Forest on Days 1-120...")
    # contamination is the expected proportion of outliers. We keep it low (1%)
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    model.fit(X_train)
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/iso_forest.pkl'
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # 2. Inference Phase: Predict on Days 121 to 150
    print("Running Inference on Days 121-150...")
    test_df = df[(df['day_index'] > 120) & (df['day_index'] <= 150)].copy()
    
    # Load model (simulating a daily cron job loading the pickle)
    loaded_model = joblib.load(model_path)
    X_test = test_df[features].values
    
    # IsolationForest returns -1 for outliers and 1 for inliers
    predictions = loaded_model.predict(X_test)
    test_df['is_anomaly'] = predictions == -1
    
    anomalies = test_df[test_df['is_anomaly']]
    
    print(f"Found {len(anomalies)} anomalies between Day 121 and 150:")
    for _, row in anomalies.iterrows():
        print(f"  - Day {row['day_index']} ({row['date']}): row_count={row['row_count']}, null_rate={row['null_rate']:.3f}, mean_val={row['mean_transaction_val']:.2f}")
    print("\n")

if __name__ == "__main__":
    train_and_infer_ml()
