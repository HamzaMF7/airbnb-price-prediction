"""Estime le prix par nuit d'un logement décrit à la main."""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.features import CATEGORICAL, NUMERIC, add_features


def estimate_price(listing: dict, model=None) -> float:
    """Renvoie le prix estimé (EUR/nuit).

    `listing` décrit le logement et le séjour. Les champs absents (avis d'un
    logement neuf, par exemple) restent vides : LightGBM sait les traiter.
    """
    model = model or joblib.load(MODELS_DIR / "best_model.joblib")
    row = pd.DataFrame([listing])
    row["amenities"] = [json.dumps(listing.get("amenities", []))]
    row["checkin"] = pd.to_datetime(row["checkin"])
    row = add_features(row).reindex(columns=CATEGORICAL + NUMERIC)
    row[NUMERIC] = row[NUMERIC].astype(float).fillna(np.nan)
    return float(model.predict(row)[0])
