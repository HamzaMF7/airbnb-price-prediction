"""Définition des modèles comparés, du plus simple au plus puissant.

Tous s'utilisent de la même façon : model.fit(X, prix) puis model.predict(X).
"""

import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import RANDOM_STATE
from src.features import CATEGORICAL, NUMERIC

# Réglages retenus par validation croisée (voir src/tune.py).
LGBM_PARAMS = {
    "n_estimators": 1800,
    "learning_rate": 0.02,
    "num_leaves": 255,
    "min_child_samples": 40,
    "colsample_bytree": 0.4,
    "subsample": 0.8,
    "subsample_freq": 1,
}


def log_target(model):
    """Entraîne sur log(prix) puis revient en euros.

    Une erreur de 20 EUR n'a pas le même sens à 50 EUR et à 800 EUR : le log
    fait raisonner le modèle en pourcentage et réduit le poids des prix extrêmes.
    """
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


def simple_linear():
    """Régression du sujet : prix = a x capacité + b."""
    columns = ColumnTransformer([("keep", "passthrough", ["accommodates"])])
    return make_pipeline(columns, LinearRegression())


def multiple_linear():
    """Régression multiple du sujet : capacité, note et avis par mois."""
    columns = ["accommodates", "review_scores_rating", "reviews_per_month"]
    prepare = ColumnTransformer([("num", SimpleImputer(strategy="median"), columns)])
    return make_pipeline(prepare, LinearRegression())


def full_linear():
    """Régression linéaire régularisée (Ridge) sur toutes les variables."""
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
    ])
    return log_target(make_pipeline(prepare, Ridge(alpha=1.0)))


def _ordinal():
    return OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, min_frequency=20
    )


def random_forest():
    prepare = ColumnTransformer([
        ("cat", _ordinal(), CATEGORICAL),
        ("num", SimpleImputer(strategy="median"), NUMERIC),
    ])
    forest = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=3, max_features=0.4,
        n_jobs=-1, random_state=RANDOM_STATE,
    )
    return log_target(make_pipeline(prepare, forest))


def gradient_boosting(**params):
    """LightGBM : chaque arbre corrige les erreurs des précédents.

    Il gère seul les valeurs manquantes, d'où l'absence d'imputation ici.
    """
    prepare = ColumnTransformer([
        ("cat", _ordinal(), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ]).set_output(transform="pandas")
    booster = lgb.LGBMRegressor(
        **{**LGBM_PARAMS, **params}, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
    )
    return log_target(make_pipeline(prepare, booster))


MODELS = {
    "Régression linéaire simple": simple_linear,
    "Régression linéaire multiple": multiple_linear,
    "Régression linéaire complète": full_linear,
    "Random Forest": random_forest,
    "Gradient boosting (LightGBM)": gradient_boosting,
}
