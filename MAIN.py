from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# تحميل النموذج والمشفّر
model = joblib.load("lightgbm_model.pkl")
le = joblib.load("label_encoder.pkl")

# تعريف التطبيق
app = FastAPI(title="Exoplanet Classifier API")

# المميزات
features = ["koi_period", "koi_duration", "koi_prad", "koi_depth"]

# شكل البيانات اللي بيستقبلها API
class PlanetData(BaseModel):
    koi_period: float
    koi_duration: float
    koi_prad: float
    koi_depth: float

@app.get("/")
def root():
    return {"message": "🚀 Exoplanet Classifier API is running"}

@app.post("/predict")
def predict(data: PlanetData):
    # تحويل البيانات لـ DataFrame
    X_input = pd.DataFrame([[data.koi_period, data.koi_duration, data.koi_prad, data.koi_depth]], 
                           columns=features)
    
    # تنبؤ
    probs = model.predict_proba(X_input)[0]
    
    results = {le.classes_[i]: float(probs[i]) for i in range(len(probs))}
    
    # أفضل تصنيف
    predicted_class = le.inverse_transform([model.predict(X_input)[0]])[0]
    
    return {
        "prediction": predicted_class,
        "probabilities": results
    }
