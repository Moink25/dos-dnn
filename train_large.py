#!/usr/bin/env python3
"""
Train the DoS DNN model on a large synthetic dataset for best generalization.
Run this script after generating data (or to re-train). The resulting model will be used by the Streamlit app.
"""
import pandas as pd
from train_model import train

data_path = 'data/generated_flows.csv'
print(f"Loading data from {data_path} ...")
df = pd.read_csv(data_path)
print(f"Loaded {len(df)} samples. Training model...")
report, cm, importances = train(df)
print("Training complete. Model and scaler saved in 'models/'.")
print("Classification report:")
print(pd.DataFrame(report).T)
print("Confusion matrix:")
print(cm)
print("Feature importances:")
for k, v in sorted(importances.items(), key=lambda x: -abs(x[1])):
    print(f"{k}: {v:.4f}")
