import numpy as np
import json
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

def evaluate_model(booster, X_test, y_test, feature_names):
    """
    Test setinde model performansını ölçer.
    XGBoost Booster nesnesini kullanarak RMSE, MAE, R² hesaplar.
    """
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=list(feature_names))
    preds = booster.predict(dtest)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    # ✅ XGBoost 2.x uyumlu best iteration erişimi
    best_iter = getattr(booster, "best_iteration", None)
    if best_iter is None:
        best_iter = 0

    best_score = getattr(booster, "best_score", None)
    if best_score is None:
        best_score = float("nan")

    metrics = {
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R2": float(r2),
        "Best Iteration": int(best_iter),
        "Best Validation RMSE": float(best_score)
    }

    Path("../reports").mkdir(exist_ok=True)
    with open("../reports/model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n📊 Performans:")
    print(f"RMSE = {rmse:.3f} | MAE = {mae:.3f} | R² = {r2:.3f}")
    print(f"🏁 En iyi iterasyon: {best_iter} | En iyi val RMSE: {best_score:.3f}")

    return metrics
