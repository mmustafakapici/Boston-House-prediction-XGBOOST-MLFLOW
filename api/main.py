from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.model_service import ModelService
from api.schemas import PredictionRequest, PredictionResponse

app = FastAPI(title="Boston House Prices API", version="1.1")

# CORS (UI erişimi için)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model servisi yükle
model_service = ModelService()

@app.get("/")
def root():
    return {"message": "🏠 Boston House Price Prediction API çalışıyor."}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    prediction = model_service.predict(request.dict())
    return PredictionResponse(predicted_price=round(prediction, 2))
