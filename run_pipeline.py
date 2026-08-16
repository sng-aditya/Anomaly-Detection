import os
import sys

# Ensure we can import from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from src.generate_metrics import generate_data
from src.z_score_detector import run_z_score_detector
from src.ml_detector import train_and_infer_ml

def main():
    print("==================================================")
    print("    Amex Anomaly Detection Hybrid Pipeline POC    ")
    print("==================================================\n")
    
    # 1. Generate Data
    generate_data(num_days=150)
    
    # 2. Run Z-Score Detection
    run_z_score_detector()
    
    # 3. Run ML Detection
    train_and_infer_ml()
    
    print("==================================================")
    print("               Pipeline Complete!                 ")
    print("==================================================")

if __name__ == "__main__":
    main()
