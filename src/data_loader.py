import pandas as pd
from pathlib import Path

def load_raw_data(file_path: Path) -> pd.DataFrame:
    """
    Ham veriyi okur ve kolon isimlerini ekler.
    """
    df = pd.read_csv(file_path, delim_whitespace=True, header=None)
    df.columns = [
        "CRIM", "ZN", "INDUS", "CHAS", "NOX",
        "RM", "AGE", "DIS", "RAD", "TAX",
        "PTRATIO", "B", "LSTAT", "MEDV"
    ]
    print(f"✅ Veri yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun.")
    return df
