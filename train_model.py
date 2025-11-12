#!/usr/bin/env python3
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.inspection import permutation_importance

def generate_data(n_samples=10000, save_path='data/generated_flows.csv', random_state=42):
    np.random.seed(random_state)
    n_dos = n_samples // 2
    n_normal = n_samples - n_dos
    # Normal traffic
    normal = pd.DataFrame({
        'flow_id': np.arange(1, n_normal+1),
        'duration': np.random.uniform(0.5, 5, n_normal),
        'total_packets': np.random.poisson(60, n_normal),
        'total_bytes': np.random.normal(30000, 5000, n_normal).clip(10000, 60000),
        'packet_rate': np.random.uniform(10, 100, n_normal),
        'avg_pkt_size': np.random.normal(500, 50, n_normal).clip(300, 700),
        'syn_flag_rate': np.random.uniform(0, 0.2, n_normal),
        'fin_flag_rate': np.random.uniform(0, 0.2, n_normal),
        'rst_flag_rate': np.random.uniform(0, 0.05, n_normal),
        'in_out_ratio': np.random.uniform(0.5, 2, n_normal),
        'label': 0
    })
    # DoS traffic
    dos = pd.DataFrame({
        'flow_id': np.arange(n_normal+1, n_samples+1),
        'duration': np.random.uniform(0.05, 1, n_dos),
        'total_packets': np.random.poisson(200, n_dos),
        'total_bytes': np.random.normal(80000, 15000, n_dos).clip(20000, 150000),
        'packet_rate': np.random.uniform(200, 1000, n_dos),
        'avg_pkt_size': np.random.normal(400, 30, n_dos).clip(200, 600),
        'syn_flag_rate': np.random.uniform(0.7, 1.0, n_dos),
        'fin_flag_rate': np.random.uniform(0, 0.05, n_dos),
        'rst_flag_rate': np.random.uniform(0, 0.2, n_dos),
        'in_out_ratio': np.random.uniform(0.05, 0.5, n_dos),
        'label': 1
    })
    df = pd.concat([normal, dos], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    return df

def train(X_df, target_col='label', model_path='models/model.pkl', scaler_path='models/scaler.pkl'):
    features = ['duration','total_packets','total_bytes','packet_rate','avg_pkt_size',
                'syn_flag_rate','fin_flag_rate','rst_flag_rate','in_out_ratio']
    assert target_col in X_df.columns, f"Missing target column: {target_col}"
    for col in features:
        assert col in X_df.columns, f"Missing feature column: {col}"
    X = X_df[features].values
    y = X_df[target_col].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    clf = MLPClassifier(hidden_layer_sizes=(256,128,64), max_iter=300, early_stopping=True, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    perm = permutation_importance(clf, X_test, y_test, n_repeats=10, random_state=42)
    importances = dict(zip(features, perm.importances_mean))
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(clf, model_path)
    joblib.dump(scaler, scaler_path)
    return report, cm, importances

if __name__ == "__main__":
    df = generate_data()
    report, cm, importances = train(df)
    print("Classification Report:\n", pd.DataFrame(report).T)
    print("Confusion Matrix:\n", cm)
    print("Feature Importances:\n", importances)
