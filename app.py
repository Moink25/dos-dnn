
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from train_model import generate_data, train

DATA_PATH = 'data/generated_flows.csv'
MODEL_PATH = 'models/model.pkl'
SCALER_PATH = 'models/scaler.pkl'
FEATURES = ['duration','total_packets','total_bytes','packet_rate','avg_pkt_size',
            'syn_flag_rate','fin_flag_rate','rst_flag_rate','in_out_ratio']
REQUIRED_COLS = ['flow_id'] + FEATURES

st.set_page_config(page_title="DoS DNN Detector", layout="wide")
st.title("🚀 DoS/DDoS Detection Demo")
st.write("A polished, interactive Streamlit app for DoS/DDoS detection using a DNN and synthetic network flow data.")

with st.sidebar:
    st.header("🧠 Generate Data")
    gen_data_btn = st.button("Generate Synthetic Data")
    st.header("🔍 Run Inference")
    uploaded_file = st.file_uploader("Upload CSV for Inference", type=["csv"])
    infer_btn = st.button("Run Inference")



def color_label(val):
    if val == 1:
        return 'background-color: #ffcccc'  # red for DoS
    else:
        return 'background-color: #ccffcc'  # green for Normal

def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    else:
        return None

def check_model_files():
    return os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)


# --- Auto-generate data on first run only ---
auto_data = not os.path.exists(DATA_PATH)
if auto_data:
    with st.spinner("Generating synthetic data (large set)..."):
        df = generate_data(n_samples=50000)  # Larger dataset for better generalization
    st.success(f"Generated {len(df)} flows and saved to {DATA_PATH}")
    st.dataframe(df.head(20))

# --- Manual data generation control ---
if gen_data_btn:
    with st.spinner("Generating synthetic data (large set)..."):
        df = generate_data(n_samples=50000)
    st.success(f"Generated {len(df)} flows and saved to {DATA_PATH}")
    st.dataframe(df.head(20))

if infer_btn:
    if not check_model_files():
        st.error("Model/scaler not found. Please refresh the page to auto-train, or click 'Train Model'.")
    else:
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
            except Exception as e:
                st.error(f"Failed to read uploaded CSV: {e}")
                df = None
        else:
            df = load_data()
        if df is None:
            st.error("No data available for inference.")
        else:
            missing = [c for c in REQUIRED_COLS if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                with st.spinner("Running inference on your flows..."):
                    clf = joblib.load(MODEL_PATH)
                    scaler = joblib.load(SCALER_PATH)
                    X = df[FEATURES].values
                    X_scaled = scaler.transform(X)
                    dos_probs = clf.predict_proba(X_scaled)[:,1]
                    preds = clf.predict(X_scaled)
                    result_df = df.copy()
                    result_df['dos_prob'] = dos_probs
                    result_df['pred'] = preds
                st.subheader("🔍 Detection Results (per flow)")
                def label_text(row):
                    return "🟥 DoS Attack" if row['pred'] == 1 else "🟩 Normal"
                result_df['Prediction'] = result_df.apply(label_text, axis=1)
                result_df['DoS Probability (%)'] = (result_df['dos_prob']*100).round(1)
                show_cols = ["flow_id"] + FEATURES + ["DoS Probability (%)", "Prediction"]
                st.dataframe(result_df[show_cols].style.applymap(color_label, subset=["Prediction"]), height=600)
                st.markdown("""
                **Legend:**
                - 🟩 Normal: Flow is likely benign
                - 🟥 DoS Attack: Flow is likely malicious (Denial of Service)
                """)
                st.subheader("📊 Probability Distribution")
                st.plotly_chart(px.histogram(result_df, x="dos_prob", nbins=20, color="Prediction", title="Predicted DoS Probabilities", labels={"dos_prob": "DoS Probability"}), use_container_width=True)
                st.subheader("🕒 Flow Timeline")
                st.plotly_chart(px.scatter(result_df, x="flow_id", y="dos_prob", color="Prediction", title="Flow ID vs DoS Probability", labels={"dos_prob": "DoS Probability"}), use_container_width=True)
                csv = result_df.to_csv(index=False).encode('utf-8')
                st.download_button("Download predictions as CSV", csv, "predictions.csv", "text/csv")
                st.info("Upload a CSV (e.g., 'data/sample_upload.csv') to test with your own flows.")
