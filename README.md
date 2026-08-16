# Hybrid Anomaly Detection Pipeline

An end-to-end Python prototype simulating an enterprise data quality monitoring system. This project demonstrates a hybrid architecture combining statistical thresholds (Z-Scores) for cold-start detection and Machine Learning (Isolation Forest) for complex multivariate anomaly detection.

## 🚀 Architecture Overview

1. **Data Warehouse Simulation (`generate_metrics.py`)**
   - Generates 150 days of synthetic time-series data quality metrics (e.g., row volumes, null rates) to mimic daily batch feeds.
   - Intentionally injects univariate anomalies (simulating pipeline failures) and multivariate anomalies (simulating subtle data drift).

2. **Phase 1: Statistical Engine (`z_score_detector.py`)**
   - Implements a 90-day rolling Z-score calculation to instantly flag massive univariate anomalies ($Z > 3$).
   - Perfect for low-latency, cold-start environments where large historical training datasets are unavailable.

3. **Phase 2: Machine Learning Engine (`ml_detector.py`)**
   - Trains an `IsolationForest` model (`scikit-learn`) on historical baseline data to capture complex, multivariate anomalies.
   - Serializes the trained model using `joblib` for automated daily batch inference.

## 🛠️ Tech Stack
- **Python** 
- **Pandas** (Data manipulation & aggregations)
- **Scikit-learn** (Isolation Forest)
- **Joblib** (Model MLOps serialization)

## 🏃 How to Run Locally

1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn joblib
   ```
2. Execute the full pipeline:
   ```bash
   python run_pipeline.py
   ```

## 📊 Sample Output

The orchestrator will run both detection engines. 
- The **Z-Score Engine** will catch the massive univariate data drop injected on Day 92.
- The **Isolation Forest** will catch the subtle multivariate shift on Day 140 that bypasses simple statistical rules.