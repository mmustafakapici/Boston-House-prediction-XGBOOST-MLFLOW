from pathlib import Path
import json

def save_model(booster, path="../models/best_model.pkl"):
    Path("../models").mkdir(exist_ok=True)
    booster.save_model(path)
    print(f"💾 Model kaydedildi: {path}")

def save_scaler(scaler, path="../data/processed/scaler.pkl"):
    import joblib
    Path("../data/processed").mkdir(exist_ok=True)
    joblib.dump(scaler, path)
    print(f"💾 Scaler kaydedildi: {path}")

def save_metadata(metrics):
    Path("../reports").mkdir(exist_ok=True)
    with open("../reports/model_summary.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("📄 Model özet raporu kaydedildi.")
