"""Séparation train/test et mesures de performance."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from src.config import RANDOM_STATE


def split_by_group(df: pd.DataFrame, group: str = "id", test_size: float = 0.2):
    """Sépare train et test sans jamais couper un logement en deux.

    Un même logement apparaît jusqu'à 3 fois (mars, juin, septembre). Un tirage
    ligne par ligne le mettrait des deux côtés : le modèle reconnaîtrait le
    logement au lieu d'estimer son prix.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    train, test = next(splitter.split(df, groups=df[group]))
    return df.iloc[train], df.iloc[test]


def score(actual: pd.Series, predicted: np.ndarray) -> dict:
    error = np.abs(actual - predicted)
    return {
        "MAE (EUR)": mean_absolute_error(actual, predicted),
        "Erreur médiane (EUR)": median_absolute_error(actual, predicted),
        "Erreur relative moyenne (%)": 100 * np.mean(error / actual),
        "À moins de 20 % (%)": 100 * np.mean(error <= 0.2 * actual),
        "R²": r2_score(actual, predicted),
    }
