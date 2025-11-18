from pydantic import BaseModel

class PredictionRequest(BaseModel):
    CRIM: float
    ZN: float
    INDUS: float
    CHAS: int
    NOX: float
    RM: float
    AGE: float
    DIS: float
    RAD: float
    TAX: float
    PTRATIO: float
    B: float
    LSTAT: float

class PredictionResponse(BaseModel):
    predicted_price: float
