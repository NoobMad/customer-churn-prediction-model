import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from src.feature_engineering import create_derived_features

app = FastAPI(title="Churn Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# Load models and transformers safely
try:
    rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
except Exception as e:
    print(f"Error loading models: {e}. Please ensure main.py has been run successfully.")

# Define input schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# Mount static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    return FileResponse("static/index.html")

@app.post("/api/predict")
def predict(data: CustomerData):
    try:
        # Convert user input to a single-row DataFrame
        df_raw = pd.DataFrame([data.model_dump()])
        df = df_raw.copy()
        
        # 1. Feature Engineering (match the training pipeline)
        df = create_derived_features(df)
        
        # 2. Encoding Binary Columns
        binary_cols = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
        for col in binary_cols:
            if col in encoders:
                df[col] = encoders[col].transform(df[col])
                
        # 3. One-Hot Encoding for multi-class columns
        multi_cat_cols = [
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaymentMethod",
        ]
        df = pd.get_dummies(df, columns=multi_cat_cols)
        if "tenure_group" in df.columns:
            df = pd.get_dummies(df, columns=["tenure_group"])
            
        df.columns = [str(c) for c in df.columns]
        
        # 4. Align features strictly with what the model expects
        expected_features = rf_model.feature_names_in_
        for col in expected_features:
            if col not in df.columns:
                df[col] = 0
        df = df[expected_features]
        
        # 5. Scale numeric features
        numeric_cols = scaler.feature_names_in_
        df[numeric_cols] = scaler.transform(df[numeric_cols])
        
        # 6. Predict Probability
        churn_prob = float(rf_model.predict_proba(df)[0][1])
        
        # Formulate a simple response
        return {
            "churn_probability": churn_prob,
            "message": "Prediction successful"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
