from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="API Prédiction - Acceptation d'un prêt personnel")

model = joblib.load(Path(__file__).parent / "model.joblib")

COLUMNS = [
    "Age", "Experience", "Income", "Family", "CCAvg", "Education",
    "Mortgage", "Securities_Account", "CD_Account", "Online", "CreditCard",
]


class Client(BaseModel):
    Age: int
    Experience: int
    Income: int          # revenu annuel en milliers de $
    Family: int          # taille du foyer
    CCAvg: float         # dépense mensuelle moyenne par carte (milliers de $)
    Education: int       # 1: Licence, 2: Master, 3: Avancé/Professionnel
    Mortgage: int        # valeur du crédit immobilier (milliers de $)
    Securities_Account: int
    CD_Account: int
    Online: int
    CreditCard: int


@app.get("/")
def home():
    return {"message": "API de prédiction d'acceptation de prêt personnel"}


@app.post("/predict")
def predict(client: Client):
    df = pd.DataFrame([client.model_dump()])[COLUMNS]
    proba = float(model.predict_proba(df)[0][1])
    return {
        "probabilite_acceptation": round(proba, 4),
        "prediction": int(proba >= 0.5),
        "decision": "Acceptera le prêt" if proba >= 0.5 else "Refusera le prêt",
    }