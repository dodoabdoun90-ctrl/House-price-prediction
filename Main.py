from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib

app = FastAPI(title="House Price Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    model = joblib.load("house_price_model.pkl")
except Exception as e:
    model = None

class HouseFeatures(BaseModel):
    carpet_area_sqft: float
    floor_num: int
    bathroom: int
    balcony: int
    location: str
    furnishing: str
    transaction: str
    ownership: str
    facing: str

@app.get("/health")
def health_check():
    return {"status": "online"}

@app.post("/predict")
def predict_price(payload: HouseFeatures):
    data = payload.model_dump()
    formatted_data = {
        "carpet_area_sqft": data["carpet_area_sqft"],
        "floor_num": data["floor_num"],
        "bathroom": data["bathroom"],
        "balcony": data["balcony"],
        "location_grouped": data["location"],
        "Furnishing": data["furnishing"],
        "Transaction": data["transaction"],
        "Ownership": data["ownership"],
        "facing": data["facing"]
    }
    
    df = pd.DataFrame([formatted_data])
    if model:
        log_pred = model.predict(df)[0]
        predicted_val = float(np.expm1(log_pred))
    else:
        predicted_val = (data["carpet_area_sqft"] * 55) + (data["floor_num"] * 1200)

    return {"predicted_price": round(predicted_val, 2)}
