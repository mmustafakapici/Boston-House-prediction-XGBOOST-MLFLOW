# ======================================
# 🧠 Boston House Prices - Dev Makefile
# ======================================
PYTHON = python
VENV_DIR = .venv
VENV_PYTHON = $(VENV_DIR)/Scripts/python

# ==========================
# 🏗️ Environment Setup
# ==========================

install-dev:
	@echo "📦 Sanal ortam oluşturuluyor..."
	if not exist $(VENV_DIR) ($(PYTHON) -m venv $(VENV_DIR))
	@echo "✅ Sanal ortam oluşturuldu: $(VENV_DIR)"
	@echo "📦 Paketler yükleniyor..."
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install -r requirements.txt
	@echo "✅ Development ortamı hazır."

activate-dev:
	@echo "👉 Windows için: .\\.venv\\Scripts\\activate"
	@echo "👉 Linux/Mac için: source .venv/bin/activate"

# ==========================
# 🧠 Model Training
# ==========================

train-dev:
	@echo "🧠 Model eğitimi başlatılıyor..."
	cd src && train.py
	@echo "✅ Model eğitimi tamamlandı."

# ==========================
# 🚀 API Layer (FastAPI)
# ==========================

api-dev:
	@echo "🚀 FastAPI servisi (port 8001) başlatılıyor..."
	$(VENV_PYTHON) -m uvicorn api.main:app --port 8001 --reload

# ==========================
# 🌐 Flask Dashboard
# ==========================

ui-dev:
	@echo "🌐 Flask Dashboard (port 7860) başlatılıyor..."
	cd ui-flask && $(VENV_PYTHON) app.py

# ==========================
# 🔄 Combined Run
# ==========================

run-all-dev:
	@echo "🚀 API ve UI birlikte başlatılıyor..."
	start cmd /k "make api-dev"
	start cmd /k "make ui-dev"


# ==========================
# 📊 MLflow Tracking Server
# ==========================

mlflow-dev:
	@echo "🚀 MLflow UI Başlatılıyor..."
	@mlflow ui --port 5000


# ==========================
# 🧹 Maintenance
# ==========================

clean-dev:
	@echo "🧹 Geçici dosyalar temizleniyor..."
	del /f /q models\*.pkl 2>nul || true
	del /f /q data\processed\*.pkl 2>nul || true
	del /f /q reports\*.json 2>nul || true
	@echo "✅ Temizlik tamamlandı."

# ==========================
# 📋 Help
# ==========================

help-dev:
	@echo ""
	@echo "🔧 Development Komutları:"
	@echo "  make install-dev   → venv oluştur + bağımlılıkları kur"
	@echo "  make activate-dev  → sanal ortamı etkinleştirme yolu göster"
	@echo "  make train-dev     → model eğitimini başlat"
	@echo "  make api-dev       → FastAPI servisini çalıştır (port 8001)"
	@echo "  make ui-dev        → Flask dashboard'u başlat (port 7860)"
	@echo "  make run-all-dev   → API ve UI'yi paralel çalıştır"
	@echo "  make mlflow-dev    → MLflow UI'yi başlat (port 5000)"	
	@echo "  make clean-dev     → geçici dosyaları temizle"
	@echo "  make help-dev      → bu yardım mesajını göster"
	
	@echo ""
