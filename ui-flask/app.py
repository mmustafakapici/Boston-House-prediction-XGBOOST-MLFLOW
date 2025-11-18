from flask import Flask, render_template, request, jsonify
import requests
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import xgboost as xgb
import os

app = Flask(__name__)

API_URL = "http://127.0.0.1:8001/predict"


# =========================================
# Ana Sayfa
# =========================================
@app.route("/")
def index():
    return render_template("index.html")


# =========================================
# Tahmin Sayfası
# =========================================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    if request.method == "POST":
        features = {key: float(request.form[key]) for key in request.form}
        try:
            response = requests.post(API_URL, json=features)
            result = response.json().get("prediction", None)
        except Exception as e:
            result = f"Hata: {e}"
    return render_template("predict.html", result=result)


# =========================================
# Raporlar Sayfası
# =========================================
@app.route("/reports")
def reports():
    metrics = {}
    feature_importance_html = None
    rmse_trend_html = None

    # --- Model metriklerini oku
    try:
        with open("../reports/model_metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)
    except FileNotFoundError:
        metrics = None

    # --- Özellik önemleri
    model_path = "../models/xgb_booster_model.json"
    if os.path.exists(model_path):
        booster = xgb.Booster()
        booster.load_model(model_path)
        importance = booster.get_score(importance_type="weight")
        importance_df = pd.DataFrame({
            "Feature": list(importance.keys()),
            "Importance": list(importance.values())
        }).sort_values(by="Importance", ascending=False)
        fig_imp = px.bar(
            importance_df, x="Importance", y="Feature", orientation="h",
            color="Importance", color_continuous_scale="Blues",
            title="📊 Özellik Önem Dereceleri (XGBoost)"
        )
        fig_imp.update_layout(template="plotly_dark", height=500, margin=dict(l=50, r=50, t=60, b=40))
        feature_importance_html = fig_imp.to_html(full_html=False)

    # --- RMSE trend grafiği (örnek veriler)
    rmse_data = pd.DataFrame({
        "Iteration": list(range(0, 400, 25)),
        "Train_RMSE": [8.9, 4.2, 2.3, 1.6, 1.1, 0.9, 0.7, 0.5, 0.4, 0.35, 0.3, 0.28, 0.25, 0.22, 0.20, 0.19],
        "Val_RMSE": [7.8, 3.9, 2.8, 2.5, 2.4, 2.35, 2.3, 2.28, 2.27, 2.26, 2.25, 2.25, 2.25, 2.26, 2.27, 2.28]
    })
    fig_rmse = go.Figure()
    fig_rmse.add_trace(go.Scatter(x=rmse_data["Iteration"], y=rmse_data["Train_RMSE"], name="Train RMSE", line=dict(color="#00fff2")))
    fig_rmse.add_trace(go.Scatter(x=rmse_data["Iteration"], y=rmse_data["Val_RMSE"], name="Validation RMSE", line=dict(color="#0077ff")))
    fig_rmse.update_layout(
        title="📈 RMSE Trend (Eğitim vs Doğrulama)",
        xaxis_title="Iteration",
        yaxis_title="RMSE",
        template="plotly_dark",
        height=400
    )
    rmse_trend_html = fig_rmse.to_html(full_html=False)

    return render_template("reports.html", metrics=metrics,
                           feature_importance_html=feature_importance_html,
                           rmse_trend_html=rmse_trend_html)


# =========================================
# Data Sayfası (Heatmap + Scatter)
# =========================================
@app.route("/data")
def data():
    try:
        df = pd.read_csv("../data/raw/housing.csv", sep=r"\s+")
        corr = df.corr()
        fig_corr = px.imshow(
            corr, color_continuous_scale="Viridis",
            title="🔗 Korelasyon Matrisi (Boston Housing)"
        )
        fig_corr.update_layout(template="plotly_dark", height=600)
        corr_html = fig_corr.to_html(full_html=False)

        fig_scatter = px.scatter(
            df, x="LSTAT", y="RM", color="MEDV",
            color_continuous_scale="Turbo",
            title="📊 LSTAT vs RM (renk: MEDV)"
        )
        fig_scatter.update_layout(template="plotly_dark", height=500)
        scatter_html = fig_scatter.to_html(full_html=False)

        stats_html = df.describe().to_html(classes="table table-dark table-striped table-bordered", border=0)
    except Exception as e:
        stats_html = f"<p class='text-warning'>Veri yüklenemedi: {e}</p>"
        corr_html = scatter_html = ""

    return render_template("data.html", stats_html=stats_html,
                           corr_html=corr_html, scatter_html=scatter_html)


# =========================================
# Gradio Stream (API üzerinden)
# =========================================

# Varsayılan (placeholder) değerler
_DEFAULTS = {
    "CRIM": 0.03, "ZN": 18.0, "INDUS": 2.3, "CHAS": 0, "NOX": 0.538, "RM": 6.5,
    "AGE": 65.2, "DIS": 4.09, "RAD": 1, "TAX": 296, "PTRATIO": 15.3, "B": 396.9, "LSTAT": 5.0
}

@app.route("/gradio", methods=["GET", "POST"])
def gradio_stream():
    single_result = None
    batch_result = None
    error_msg = None

    if request.method == "POST":
        try:
            # 1) JSON dosyası varsa batch/tekil çalıştır
            if "json_file" in request.files and request.files["json_file"].filename:
                try:
                    payload = json.load(request.files["json_file"])
                except Exception as e:
                    return render_template("gradio.html", error_msg=f"Geçersiz JSON: {e}", sample_json=_SAMPLE_JSON)

                if isinstance(payload, dict):
                    r = requests.post("http://127.0.0.1:8001/predict", json=payload)
                    batch_result = r.json()
                elif isinstance(payload, list):
                    outs = []
                    for row in payload:
                        rr = requests.post("http://127.0.0.1:8001/predict", json=row)
                        outs.append(rr.json())
                    batch_result = outs
                else:
                    error_msg = "JSON formatı dict veya list olmalı."

            # 2) Aksi halde formdan gelen tekil tahmin (boşlar default ile doldurulacak)
            else:
                features = {}
                for k, dv in _DEFAULTS.items():
                    raw = request.form.get(k, "")
                    raw = raw.strip() if isinstance(raw, str) else raw
                    features[k] = float(raw) if raw not in ("", None) else dv

                # Hiç alan gönderilmemişse de defaultlarla çalış
                r = requests.post("http://127.0.0.1:8001/predict", json=features)
                single_result = r.json()

        except Exception as e:
            error_msg = f"İstek hatası: {e}"

    return render_template(
        "gradio.html",
        single_result=single_result,
        batch_result=batch_result,
        error_msg=error_msg,
        sample_json=_SAMPLE_JSON,
        defaults=_DEFAULTS  
    )


# örnek JSON’u kullanıcıya göstermek için:
_SAMPLE_JSON = {
    "single": {
        "CRIM": 0.03, "ZN": 18, "INDUS": 2.3, "CHAS": 0, "NOX": 0.5, "RM": 6.0,
        "AGE": 38, "DIS": 4.0, "RAD": 13, "TAX": 300, "PTRATIO": 15, "B": 390, "LSTAT": 4
    },
    "batch": [
        {"CRIM": 0.06, "ZN": 0, "INDUS": 2.3, "CHAS": 0, "NOX": 0.5, "RM": 5.9, "AGE": 65,
         "DIS": 4.0, "RAD": 1, "TAX": 296, "PTRATIO": 15.3, "B": 396.9, "LSTAT": 7.0},
        {"CRIM": 0.02, "ZN": 12, "INDUS": 7, "CHAS": 0, "NOX": 0.47, "RM": 6.7, "AGE": 56,
         "DIS": 3.5, "RAD": 5, "TAX": 311, "PTRATIO": 16.5, "B": 392.1, "LSTAT": 3.5}
    ]
}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=True)
