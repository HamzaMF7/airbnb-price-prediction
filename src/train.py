"""Entraîne les modèles, les compare sur le test et sauvegarde le meilleur.

Usage : python -m src.train
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd

from src.config import CITY_LABELS, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from src.evaluation import score, split_by_group
from src.features import add_features
from src.models import MODELS, gradient_boosting

BEST = "Gradient boosting (LightGBM)"


def by_segment(test: pd.DataFrame, predicted) -> pd.DataFrame:
    """Détaille les performances du meilleur modèle par sous-groupe.

    Le R² est omis : il n'a pas de sens sur une tranche étroite de prix.
    """
    test = test.assign(predicted=predicted)
    segments = {
        **{CITY_LABELS[c]: test["city"] == c for c in CITY_LABELS},
        "Moins de 100 EUR": test["price"] < 100,
        "100 à 200 EUR": test["price"].between(100, 200, inclusive="left"),
        "200 à 400 EUR": test["price"].between(200, 400, inclusive="left"),
        "400 EUR et plus": test["price"] >= 400,
        "Logements sans avis": test["number_of_reviews"] == 0,
        "Séjours de 28 nuits et plus": test["nights"] >= 28,
    }
    rows = [
        {"segment": name, "lignes": int(mask.sum()),
         **score(test.loc[mask, "price"], test.loc[mask, "predicted"])}
        for name, mask in segments.items()
    ]
    return pd.DataFrame(rows).set_index("segment").drop(columns="R²").round(3)


def robustness(df: pd.DataFrame) -> pd.DataFrame:
    """Même modèle, trois façons de séparer train et test."""
    df = df.assign(row=range(len(df)))
    rows = []
    for label, group in {
        "Ligne par ligne (fuite)": "row",
        "Par logement (retenu)": "id",
        "Par hôte (plus sévère)": "host_id",
    }.items():
        train, test = split_by_group(df, group)
        model = gradient_boosting().fit(train, train["price"])
        rows.append({"séparation": label, **score(test["price"], model.predict(test))})
    return pd.DataFrame(rows).set_index("séparation").round(3)


def save_model(model) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=MODELS_DIR, suffix=".joblib.tmp", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        joblib.dump(model, temporary_path, compress=3)
        temporary_path.replace(MODELS_DIR / "best_model.joblib")
    finally:
        temporary_path.unlink(missing_ok=True)


def main(*, model_only: bool = False) -> None:
    df = add_features(pd.read_parquet(PROCESSED_DIR / "listings_clean.parquet"))
    train, test = split_by_group(df)
    print(f"train : {len(train)} lignes, test : {len(test)} lignes")
    if model_only:
        model = MODELS[BEST]().fit(train, train["price"])
        save_model(model)
        metrics = score(test["price"], model.predict(test))
        print(f"{BEST} : MAE = {metrics['MAE (EUR)']:.1f} EUR")
        return

    results, predictions = {}, test[["id", "city", "price"]].copy()
    median = train.groupby("city")["price"].median()
    predictions["Prix médian de la ville"] = test["city"].map(median)
    results["Prix médian de la ville"] = score(
        test["price"], predictions["Prix médian de la ville"]
    )
    for name, build in MODELS.items():
        model = build().fit(train, train["price"])
        predictions[name] = model.predict(test)
        results[name] = score(test["price"], predictions[name])
        print(f"{name:32} MAE = {results[name]['MAE (EUR)']:.1f} EUR", flush=True)
        if name == BEST:
            save_model(model)

    REPORTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(results).T.round(3).rename_axis("modèle").to_csv(REPORTS_DIR / "results.csv")
    by_segment(test, predictions[BEST]).to_csv(REPORTS_DIR / "results_by_segment.csv")
    robustness(df).to_csv(REPORTS_DIR / "robustness.csv")
    predictions.to_parquet(PROCESSED_DIR / "test_predictions.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-only", action="store_true", help="Entraîne uniquement LightGBM pour l’application.")
    main(model_only=parser.parse_args().model_only)
