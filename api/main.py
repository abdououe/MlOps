"""HTTP API for loading the OPCVM production model and scoring observations."""

from __future__ import annotations

import sys
import os
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ml.production import DEFAULT_MODEL_PATH, UnknownSeriesError, predict_observation

MODEL_PATH = Path(os.environ.get("MAROCFINWATCH_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
CONSOLIDATED_PATH = PROJECT_DIR / "data" / "processed" / "opcvm_consolide.csv"


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: date
    categorie: str = Field(min_length=1)
    tableau: str = Field(min_length=1)
    indicateur: str = Field(min_length=1)
    valeur: float = Field()


app = FastAPI(
    title="MarocFinWatch API",
    version="1",
    description="API de prédiction des anomalies synthetiques des OPCVM.",
)


def _load_history() -> pd.DataFrame:
    history = pd.read_csv(CONSOLIDATED_PATH, encoding="utf-8-sig", low_memory=False)
    history["date"] = pd.to_datetime(history["date"], errors="coerce")
    if history["date"].isna().any():
        raise RuntimeError("Le jeu consolide contient une date invalide.")
    return history


@app.on_event("startup")
def load_resources() -> None:
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Modèle de production introuvable : {MODEL_PATH}")
    app.state.bundle = joblib.load(MODEL_PATH)
    app.state.history = _load_history()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_name": app.state.bundle["model_name"],
        "model_version": app.state.bundle["version"],
        "trained_series": len(app.state.bundle["series_models"]),
    }


@app.get("/series")
def series() -> dict[str, Any]:
    available = sorted(app.state.bundle["series_models"])
    return {
        "count": len(available),
        "series": [
            {"categorie": category, "tableau": table, "indicateur": indicator}
            for category, table, indicator in available
        ],
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    try:
        return predict_observation(
            app.state.bundle,
            app.state.history,
            {
                "date": request.date.isoformat(),
                "categorie": request.categorie,
                "tableau": request.tableau,
                "indicateur": request.indicateur,
                "valeur": request.valeur,
            },
        )
    except UnknownSeriesError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
