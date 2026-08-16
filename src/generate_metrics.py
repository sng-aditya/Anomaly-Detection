import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_data(num_days=150):
    print(f"Generating {num_days} days of synthetic metrics...")
    
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(num_days)]
    
    # Baseline normal metrics
    np.random.seed(42)
    row_count = np.random.normal(100000, 5000, num_days).astype(int)
    null_rate = np.random.normal(0.005, 0.001, num_days)
    mean_transaction_val = np.random.normal(50.0, 2.0, num_days)
    
    # Ensure no negative values
    null_rate = np.clip(null_rate, 0, 1)
    
    df = pd.DataFrame({
        'date': dates,
        'day_index': range(1, num_days + 1),
        'row_count': row_count,
        'null_rate': null_rate,
        'mean_transaction_val': mean_transaction_val
    })
    
    # Inject Anomalies
    
    # 1. Day 92 Anomaly: Massive drop in row volume (pipeline failure)
    # This should be caught by the Z-Score logic
    df.loc[df['day_index'] == 92, 'row_count'] = 20000
    
    # 2. Day 125 Anomaly: Spike in null rate (upstream data format change)
    # This should be caught by the Isolation Forest
    df.loc[df['day_index'] == 125, 'null_rate'] = 0.05
    
    # 3. Day 140 Anomaly: Both metrics off slightly (multivariate anomaly)
    df.loc[df['day_index'] == 140, 'row_count'] = 70000
    df.loc[df['day_index'] == 140, 'mean_transaction_val'] = 40.0
    
    os.makedirs('data', exist_ok=True)
    csv_path = 'data/daily_metrics.csv'
    df.to_csv(csv_path, index=False)
    print(f"Saved synthetic data to {csv_path}\n")

if __name__ == "__main__":
    generate_data()
