import kagglehub
from pathlib import Path
import shutil

def download_dataset(dataset_name: str = "vikrishnan/boston-house-prices") -> Path:
    """
    Kaggle üzerinden Boston Housing datasetini indirir.
    Eğer data/raw klasöründe veri zaten varsa indirmez.
    """

    raw_dir = Path("../data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 🔍 Veri zaten mevcut mu?
    existing_files = list(raw_dir.glob("*.csv"))
    if existing_files:
        print(f"⚡ Mevcut veri bulundu: {existing_files[0].name}")
        print("⏩ İndirme atlandı, mevcut dosya kullanılacak.")
        return raw_dir

    # 📥 Veri indiriliyor
    print("📥 Veri indiriliyor Kaggle'dan...")
    path = kagglehub.dataset_download(dataset_name)

    for file in Path(path).glob("*"):
        shutil.copy(file, raw_dir / file.name)

    print(f"✅ Veri indirildi: {raw_dir.resolve()}")
    return raw_dir


