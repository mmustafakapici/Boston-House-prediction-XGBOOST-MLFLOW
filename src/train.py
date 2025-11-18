"""
Training pipeline script for Boston Housing ML project.

Adımlar:
1️⃣ Data Download
2️⃣ Data Load
3️⃣ Data Preprocessing
4️⃣ Model Training
5️⃣ Evaluation
6️⃣ Save Artifacts (Model, Scaler, Metrics)
7️⃣ MLflow Logging
"""

import warnings
warnings.filterwarnings("ignore")  # ✅ Tüm uyarıları susturur

import traceback
from pathlib import Path

# Modüller
from data_download import download_dataset
from data_loader import load_raw_data
from data_preprocessing import preprocess_data
from model import train_xgboost
from evaluate import evaluate_model
from utils import save_model, save_scaler, save_metadata
from mlflow_utils import init_mlflow, log_run  


def main():
    print("\n🏗️ Boston Housing ML Pipeline Başlatılıyor...\n")
    try:
        # ============================================================== #
        # 1️⃣ Veri İndirme (Kaggle -> data/raw)
        # ============================================================== #
        raw_dir = download_dataset()
        raw_file = next(Path(raw_dir).glob("*.csv"), None)
        if not raw_file:
            raise FileNotFoundError("❌ Ham veri dosyası bulunamadı (data/raw klasörü boş).")

        # ============================================================== #
        # 2️⃣ Veri Yükleme
        # ============================================================== #
        df = load_raw_data(raw_file)

        # ============================================================== #
        # 3️⃣ Veri Ön İşleme
        # ============================================================== #
        X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess_data(df)
        feature_names = df.drop(columns=["MEDV"]).columns

        # ============================================================== #
        # 4️⃣ Model Eğitimi
        # ============================================================== #
        booster = train_xgboost(X_train, X_val, y_train, y_val, feature_names)

        # ============================================================== #
        # 5️⃣ Model Değerlendirmesi
        # ============================================================== #
        metrics = evaluate_model(booster, X_test, y_test, feature_names)

        # ============================================================== #
        # 6️⃣ Model, Scaler ve Metriklerin Kaydedilmesi
        # ============================================================== #
        model_path = "../models/best_model.pkl"
        scaler_path = "../data/processed/scaler.pkl"

        save_model(booster, model_path)
        save_scaler(scaler, scaler_path)
        save_metadata(metrics)

        # ============================================================== #
        # 7️⃣ MLflow Logging
        # ============================================================== #
        print("\n🧠 MLflow kayıtları başlatılıyor...")
        init_mlflow("BostonHousing")

        xgb_params = {
            "learning_rate": 0.05,
            "max_depth": 6,
            "n_estimators": 400,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:squarederror",
        }

        log_run(
            model=booster,
            params=xgb_params,
            metrics=metrics,
            artifacts=[model_path, scaler_path, "../reports/model_metrics.json"],
            tag="training",
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            feature_names=feature_names
        )

        print("\n✅ Pipeline başarıyla tamamlandı!")
        print("📁 Modeller: models/")
        print("📄 Raporlar: reports/")
        print("📊 MLflow: http://127.0.0.1:5000\n")

    except Exception:
        print("🚨 Pipeline sırasında bir hata oluştu!")
        print(traceback.format_exc())


if __name__ == "__main__":
    main()
