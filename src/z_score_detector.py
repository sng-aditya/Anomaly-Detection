import pandas as pd
import numpy as np

def run_z_score_detector():
    print("--- Running Z-Score Anomaly Detection (Phase 1) ---")
    df = pd.read_csv('data/daily_metrics.csv')
    
    # We simulate running this from Day 91 to Day 120
    # For each day, we look at the previous 90 days
    metrics = ['row_count', 'null_rate', 'mean_transaction_val']
    
    anomalies_found = []
    
    for day in range(91, 121):
        current_day_data = df[df['day_index'] == day].iloc[0]
        
        # Get historical 90-day window
        history = df[(df['day_index'] >= day - 90) & (df['day_index'] < day)]
        
        is_anomaly = False
        reasons = []
        
        for m in metrics:
            mean = history[m].mean()
            std = history[m].std()
            
            # Prevent division by zero if std is 0
            if std == 0:
                continue
                
            z_score = abs(current_day_data[m] - mean) / std
            
            if z_score > 3:
                is_anomaly = True
                reasons.append(f"{m} (Z={z_score:.2f})")
                
        if is_anomaly:
            anomalies_found.append({
                'day': day,
                'date': current_day_data['date'],
                'reasons': ", ".join(reasons)
            })
            
    print(f"Found {len(anomalies_found)} anomalies between Day 91 and 120:")
    for a in anomalies_found:
        print(f"  - Day {a['day']} ({a['date']}): {a['reasons']}")
    print("\n")

if __name__ == "__main__":
    run_z_score_detector()
