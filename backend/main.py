from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from tensorflow import keras
import os

app = FastAPI(title="Bank Customer Churn Prediction API")

# Load model and preprocessor
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model", "churn_model.keras"))
preprocessor_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model", "churn_preprocessor.pkl"))

try:
    model = keras.models.load_model(model_path)
    preprocessor = joblib.load(preprocessor_path)
except Exception as e:
    print(f"Error loading model/preprocessor: {e}")
    model = None
    preprocessor = None

class ChurnPredictionRequest(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float

class ChurnPredictionResponse(BaseModel):
    churn_probability: float
    will_churn: bool

@app.post("/predict", response_model=ChurnPredictionResponse)
def predict_churn(request: ChurnPredictionRequest):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=500, detail="Model or preprocessor not loaded. Check server logs.")

    # Create a DataFrame from the request data
    input_data = pd.DataFrame([request.model_dump()])

    try:
        # Preprocess the data
        processed_data = preprocessor.transform(input_data)
        
        # Make prediction
        prediction_prob = model.predict(processed_data)[0][0]
        will_churn = bool(prediction_prob >= 0.5)

        return ChurnPredictionResponse(
            churn_probability=float(prediction_prob),
            will_churn=will_churn
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
