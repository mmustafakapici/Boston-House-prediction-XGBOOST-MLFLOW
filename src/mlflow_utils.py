import mlflow
import mlflow.xgboost
from mlflow.models import infer_signature
from datetime import datetime
from pathlib import Path
import os
import platform
import pandas as pd
import xgboost as xgb


def init_mlflow(experiment_name="BostonHousing"):
    """MLflow deneyi başlatır (Windows ve Linux uyumlu)."""
    tracking_dir = Path(__file__).resolve().parents[1] / "mlruns"
    if platform.system() == "Windows":
        uri = "file:///" + str(tracking_dir).replace("\\", "/")
    else:
        uri = f"file://{tracking_dir}"

    os.makedirs(tracking_dir, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    print(f"🚀 MLflow Tracking Başlatıldı: {experiment_name}")
    print(f"💾 Log klasörü: {tracking_dir}")


def log_run(
        model,
        params,
        metrics,
        artifacts=None,
        tag="production",
        X_train=None,
        y_train=None,
        X_test=None,
        y_test=None,
        feature_names=None,
):
    """
    Modeli, verisetini, imzasını ve parametrelerini MLflow'a loglar.
    """
    with mlflow.start_run(run_name=f"{tag}-{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
        # Parametre & metrik kayıtları
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # 🔁 Autologging (manuel model loglanacak)
        mlflow.xgboost.autolog(log_models=False)

        # 🔍 Dataset tracing (örnekleme ile)
        if X_train is not None and y_train is not None:
            # NumPy array kontrolü
            if not isinstance(X_train, pd.DataFrame):
                X_train = pd.DataFrame(
                    X_train,
                    columns=feature_names
                    if feature_names is not None
                    else [f"f{i}" for i in range(X_train.shape[1])],
                )
            if not isinstance(y_train, pd.Series):
                y_train = pd.Series(y_train, name="MEDV")

            # Train örneğini hazırla ve logla
            train_df = X_train.copy()
            train_df["MEDV"] = y_train.values
            sample_df = train_df.sample(min(100, len(train_df)))
            mlflow.log_artifact(save_temp_csv(sample_df, "train_sample.csv"))
            print("📦 Train dataset örneği MLflow'a loglandı.")

        # 🔍 Model signature (girdi-çıktı yapısı)
        if X_test is not None and y_test is not None:
            if not isinstance(X_test, pd.DataFrame):
                X_test = pd.DataFrame(
                    X_test,
                    columns=feature_names
                    if feature_names is not None
                    else [f"f{i}" for i in range(X_test.shape[1])],
                )
            dtest = xgb.DMatrix(X_test, feature_names=X_test.columns.to_list())
            preds = model.predict(dtest)
            signature = infer_signature(X_test, preds)
        else:
            signature = None

        # 🔐 Model loglama + registry entegrasyonu
        mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="model",
            registered_model_name="BostonHousingModel",
            signature=signature,
            input_example=X_test.head(1) if X_test is not None else None,
        )

        # Ek artefaktlar (metrics.json, scaler, vb.)
        if artifacts:
            for art in artifacts:
                mlflow.log_artifact(art)

        mlflow.set_tag("stage", tag)
        print("✅ Model, signature ve dataset bilgileri MLflow'a loglandı.")

        # Registry versiyon kontrolü
        try:
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions("name='BostonHousingModel'")
            latest = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]
            client.transition_model_version_stage(
                name="BostonHousingModel",
                version=latest.version,
                stage="Production",
                archive_existing_versions=True,
            )
            print(f"🚀 Model Registry'e eklendi → Version {latest.version} (Production)")
        except Exception as e:
            print(f"⚠️ Model Registry'e eklenirken hata: {e}")


def save_temp_csv(df, name="temp.csv"):
    """Verilen DataFrame'i geçici CSV olarak kaydedip yolunu döndürür."""
    temp_path = Path(__file__).resolve().parents[1] / "reports" / name
    os.makedirs(temp_path.parent, exist_ok=True)
    df.to_csv(temp_path, index=False)
    return str(temp_path)
