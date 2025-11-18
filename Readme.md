## 🧠 **Boston Housing ML Pipeline**

> End-to-end ML pipeline for predicting Boston house prices, built with **XGBoost**, **MLflow**, **FastAPI**, and **Flask UI** integration.

---

### 🏗️ **Project Overview**

This project demonstrates a complete, reproducible machine learning workflow:

1️⃣ Data download from Kaggle
2️⃣ Data loading and preprocessing
3️⃣ Model training with XGBoost
4️⃣ Performance evaluation (RMSE, MAE, R²)
5️⃣ Model versioning via MLflow
6️⃣ REST API deployment with FastAPI
7️⃣ Interactive UI (Flask + Gradio stream)

---

### 📁 **Directory Structure**

```bash
boston-house-prices/
│
├── data/
│   ├── raw/                 # Original Kaggle dataset
│   ├── processed/           # Cleaned/scaled datasets and scaler.pkl
│
├── notebooks/
│   ├── 01_eda.ipynb         # Exploratory Data Analysis
│   ├── 02_model_training.ipynb
│
├── src/
│   ├── train.py             # Main ML pipeline with MLflow tracking
│   ├── mlflow_utils.py      # MLflow init and registry handling
│   ├── data_loader.py       # Data loading
│   ├── data_preprocessing.py
│   ├── model.py             # XGBoost training
│   ├── evaluate.py          # Metrics and reports
│   ├── utils.py             # File helpers (save_model, save_scaler)
│
├── api/
│   ├── main.py              # FastAPI entrypoint
│   ├── model_service.py     # Loads MLflow or local model + scaler
│   ├── schemas.py           # Pydantic request/response models
│
├── ui-flask/
│   ├── app.py               # Flask web app with Gradio stream
│   └── templates/           # HTML templates
│
├── models/                  # Saved models
├── mlruns/                  # MLflow tracking & registry
├── reports/                 # Evaluation reports
├── requirements.txt
├── Makefile
└── README.md
```

---

### ⚙️ **Setup Instructions**

#### 1️⃣ Create and activate virtual environment

```bash
python -m venv .venv
.\.venv\Scripts\activate      # (Windows)
source .venv/bin/activate     # (Linux/Mac)
```

#### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

### 🚀 **Run the Training Pipeline**

```bash
python src/train.py
```

✔️ Downloads and preprocesses data
✔️ Trains XGBoost model
✔️ Saves model and scaler
✔️ Logs metrics & model to **MLflow Model Registry**

---

### 📊 **Launch MLflow Tracking UI**

```bash
mlflow ui --port 5000
```

Visit → **[http://127.0.0.1:5000](http://127.0.0.1:5000)**
Here you can inspect metrics, params, and model versions.

---

### 🧠 **Run API Server (FastAPI)**

```bash
uvicorn api.main:app --port 8001 --reload
```

📍 Endpoint:
`POST http://127.0.0.1:8001/predict`

Example request:

```bash
curl -X POST "http://127.0.0.1:8001/predict" \
-H "Content-Type: application/json" \
-d "{\"CRIM\":0.03,\"ZN\":18.0,\"INDUS\":2.3,\"CHAS\":0,\"NOX\":0.538,\"RM\":6.5,\"AGE\":65.2,\"DIS\":4.09,\"RAD\":1,\"TAX\":296,\"PTRATIO\":15.3,\"B\":396.9,\"LSTAT\":5.0}"
```

Response:

```json
{ "predicted_price": 25.37 }
```

---

### 💻 **Run Flask + Gradio Web UI**

```bash
cd ui-flask
python app.py
```

- Web form with input fields and placeholders
- "🧩 Varsayılanları Doldur" button for sample data
- Batch upload via JSON (Gradio stream integration)

---

### 🧩 **MLflow Model Registry Integration**

Every model training run is versioned under **`BostonHousingModel`** registry entry.

- Latest run → automatically transitions to **Production**
- FastAPI API automatically loads model from registry:

  ```python
  model = mlflow.xgboost.load_model("models:/BostonHousingModel/Production")
  ```

- If registry is unavailable → fallback to local model `models/best_model.pkl`

---

### 🔁 **Makefile (for development)**

```makefile
# Set up environment and dependencies
setup-dev:
	python -m venv .venv && .\.venv\Scripts\activate && pip install -r requirements.txt

# Run ML pipeline
train-dev:
	.\.venv\Scripts\activate && python src/train.py

# Launch MLflow UI
mlflow-dev:
	.\.venv\Scripts\activate && mlflow ui --port 5000

# Run FastAPI server
api-dev:
	.\.venv\Scripts\activate && uvicorn api.main:app --port 8001 --reload

# Run Flask UI
ui-dev:
	.\.venv\Scripts\activate && python ui-flask/app.py
```

---

### 🧾 **Technologies Used**

| Component           | Technology                       |
| ------------------- | -------------------------------- |
| Data Loading        | pandas, kagglehub                |
| Modeling            | XGBoost                          |
| Experiment Tracking | MLflow                           |
| API                 | FastAPI                          |
| UI                  | Flask + Bootstrap + Gradio       |
| Deployment Ready    | Makefile, Docker-ready structure |

---

### 📈 **Future Enhancements**

- 🔄 Auto-reload when new Production model is published in MLflow
- ☁️ Deploy API via Docker + Render / AWS ECS
- 🧮 Add model explainability (SHAP)
- 📊 Add monitoring (Prometheus + Grafana)

---

### 👤 **Author**

**Mustafa Kapıcı**
Bilgisayar Mühendisi / AI & ML Engineer
🚀 [AILAYZER LTD](https://mustafakapici.software) — Machine Learning Solutions

---

### 🛡️ Lisans

Bu proje MIT lisansı altında yayımlanmıştır. Detaylar için `LICENSE` dosyasına bakın.

---
