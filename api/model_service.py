import os
import xgboost as xgb
import joblib
import pandas as pd
from pathlib import Path
import mlflow.xgboost
from mlflow.tracking import MlflowClient

class ModelService:
    def __init__(self):
        print("🚀 Model servisi başlatılıyor...")

        self.feature_names = [
            "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
            "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
        ]

        self.model = None
        self.scaler = None
        self.load_model_and_scaler()

    def load_model_and_scaler(self):
        """
        MLflow Model Registry'de Production model varsa onu yükler,
        yoksa local backup modelini (`models/best_model.pkl`) kullanır.
        """
        try:
            print("🔍 MLflow Registry kontrol ediliyor...")
            client = MlflowClient()
            registered_models = [m.name for m in client.search_registered_models()]
            if "BostonHousingModel" in registered_models:
                print("📦 Production model MLflow'tan yükleniyor...")
                self.model = mlflow.xgboost.load_model("models:/BostonHousingModel/Production")
            else:
                raise Exception("Registry'de model bulunamadı, local modele geçiliyor.")
        except Exception as e:
            print(f"⚠️ MLflow model yüklenemedi: {e}")
            model_path = Path("models/best_model.pkl")
            if not model_path.exists():
                raise FileNotFoundError("❌ Model dosyası bulunamadı. Önce train.py'yi çalıştırın.")
            self.model = xgb.Booster()
            self.model.load_model(model_path)

        # Scaler yükle
        scaler_path = Path("data/processed/scaler.pkl")
        if not scaler_path.exists():
            raise FileNotFoundError("❌ Scaler dosyası bulunamadı. Lütfen preprocess aşamasını tamamlayın.")
        self.scaler = joblib.load(scaler_path)

        print("✅ Model ve Scaler başarıyla yüklendi.")

    def predict(self, data: dict):
        """Gelen veriyi ölçekleyip tahmin üretir."""
        df = pd.DataFrame([data])
        df_scaled = self.scaler.transform(df)
        dtest = xgb.DMatrix(df_scaled, feature_names=self.feature_names)
        prediction = float(self.model.predict(dtest)[0])
        return prediction
