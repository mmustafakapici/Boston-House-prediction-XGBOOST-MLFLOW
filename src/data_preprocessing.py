import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

def preprocess_data(df: pd.DataFrame):
    """
    Temel veri temizleme ve ön işleme adımları:
      - Çarpık kolonlarda log dönüşümü
      - Train/val/test ayrımı
      - Ölçekleme
    """
    print("🧹 Veri ön işleme başlatılıyor...")

    skewed = ["CRIM", "ZN", "RAD", "TAX"]
    for col in skewed:
        df[col] = np.log1p(df[col])

    X = df.drop(columns=["MEDV"])
    y = df["MEDV"]

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print("✅ Ölçekleme ve bölme tamamlandı.")
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler
