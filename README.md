

# DoS/DDoS Detection DNN (Streamlit Demo)

A Linux-ready, single-app Streamlit project for demonstrating Denial-of-Service (DoS) detection using a small DNN (MLPClassifier) on synthetic network flow data. Designed for fast demo, easy testing, and clear results.

---

## Features
- **No manual data/model steps in UI**: Data and model are prepared via scripts, not the web UI.
- **Large synthetic dataset**: 50,000+ flows, realistic features for Normal and DoS traffic.
- **MLPClassifier**: Trained on generated data, model and scaler saved for inference.
- **Streamlit UI**: For inference only—upload a CSV or use generated data, view results, download predictions, and see interactive plots.
- **Color-coded, human-friendly output**: Results table, probability histogram, timeline, and CSV export.

---

## Project Structure

```
dos-dnn-streamlit/
├── app.py                # Streamlit app (inference only)
├── train_model.py        # Data generation & training logic
├── train_large.py        # Script to train model on large data
├── requirements.txt      # Python dependencies
├── README.md             # This documentation
├── data/
│   ├── generated_flows.csv   # Large synthetic dataset (auto-generated)
│   └── sample_upload.csv     # Example CSV for upload/inference
└── models/
	 ├── model.pkl         # Trained MLPClassifier (auto-generated)
	 └── scaler.pkl        # StandardScaler (auto-generated)
```

---

## Setup & Usage

1. **Install dependencies**
	```bash
	python3 -m venv venv
	source venv/bin/activate
	pip install -r requirements.txt
	```

2. **Generate data**
	```bash
	python3 -c "from train_model import generate_data; generate_data(n_samples=50000)"
	# Or just run the app and it will auto-generate data if missing
	```

3. **Train the model**
	```bash
	python3 train_large.py
	```

4. **Run the Streamlit app**
	```bash
	streamlit run app.py
	```

5. **Inference**
	- Upload a CSV (e.g., `data/sample_upload.csv`) or use the generated data.
	- View color-coded results, download predictions, and explore interactive plots.

---

## Input Data Format

CSV columns (for both training and inference):

```
flow_id,duration,total_packets,total_bytes,packet_rate,avg_pkt_size,syn_flag_rate,fin_flag_rate,rst_flag_rate,in_out_ratio,label
```
- `flow_id`: Unique integer for each flow
- `duration`: Duration of flow (seconds)
- `total_packets`: Total packets in flow
- `total_bytes`: Total bytes in flow
- `packet_rate`: Packets per second
- `avg_pkt_size`: Average packet size (bytes)
- `syn_flag_rate`: SYN flag rate (0-1)
- `fin_flag_rate`: FIN flag rate (0-1)
- `rst_flag_rate`: RST flag rate (0-1)
- `in_out_ratio`: Ratio of incoming to outgoing packets
- `label`: 0 (Normal), 1 (DoS) — optional for inference

Example row:
```
1,0.8,55,27000,60,490,0.05,0.12,0.01,1.1,0
```

---

## Output

- **Table**: Each flow with all features, predicted DoS probability (as %), and a color-coded label:
  - 🟩 Normal: Likely benign
  - 🟥 DoS Attack: Likely malicious
- **Plots**:
  - Histogram: Distribution of predicted DoS probabilities
  - Timeline: Flow ID vs DoS probability
- **CSV Download**: All results, including predictions, as CSV

---

## Variables & Model Details

- **Features used for training/inference**:
  - `duration`, `total_packets`, `total_bytes`, `packet_rate`, `avg_pkt_size`, `syn_flag_rate`, `fin_flag_rate`, `rst_flag_rate`, `in_out_ratio`
- **Model**: `MLPClassifier(hidden_layer_sizes=(256,128,64), max_iter=300, early_stopping=True, random_state=42)`
- **Scaler**: `StandardScaler()`
- **Data split**: 80% train, 20% test (for metrics)
- **Model/Scaler files**: Saved in `models/` as `model.pkl` and `scaler.pkl`

---

## Example: Upload CSV for Inference

You can use `data/sample_upload.csv` as a test file. The app will show:
- DoS probability for each flow
- Color-coded prediction (🟩/🟥)
- Downloadable results

---

## Troubleshooting
- If you see errors about missing data/model, run the data generation and training steps above.
- Make sure you are in the correct directory when running scripts.
- For best results, always train on the latest generated data.

---

## License
MIT
