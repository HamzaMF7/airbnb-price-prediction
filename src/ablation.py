"""Mesure l'utilité de chaque famille de variables en la retirant du modèle.

Vérifie aussi l'intérêt d'entraîner sur log(prix) plutôt que sur le prix.

Usage : python -m src.ablation
"""

import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation import split_by_group
from src.features import AMENITIES, add_features
from src.models import gradient_boosting

FAMILIES = {
    "Séjour (date, durée)": ["nights", "checkin_month", "checkin_weekday", "lead_days"],
    "Localisation": ["latitude", "longitude", "distance_center_km", "neighbourhood_cleansed"],
    "Taille": ["accommodates", "bedrooms", "beds", "bathrooms"],
    "Équipements": ["amenities_count", *AMENITIES],
    "Avis": [
        "number_of_reviews", "reviews_per_month", "review_scores_rating",
        "review_scores_cleanliness", "review_scores_location", "review_scores_value",
    ],
    "Hôte": ["host_is_superhost", "hosts_time_as_host_years", "calculated_host_listings_count"],
}


def main() -> None:
    df = add_features(pd.read_parquet(PROCESSED_DIR / "listings_clean.parquet"))
    train, _ = split_by_group(df)            # le test n'est pas utilisé
    fit, valid = split_by_group(train)       # validation prise dans le train

    def validation_mae(hidden: list[str]) -> float:
        # Une colonne constante n'apporte plus aucune information au modèle.
        blank = {column: 0 if df[column].dtype.kind in "iufb" else "x" for column in hidden}
        model = gradient_boosting().fit(fit.assign(**blank), fit["price"])
        return mean_absolute_error(valid["price"], model.predict(valid.assign(**blank)))

    reference = validation_mae([])
    rows = [{"famille retirée": "(aucune)", "MAE (EUR)": reference, "hausse (EUR)": 0.0}]
    for family, columns in FAMILIES.items():
        mae = validation_mae(columns)
        rows.append({"famille retirée": family, "MAE (EUR)": mae, "hausse (EUR)": mae - reference})
        print(rows[-1], flush=True)

    without_log = gradient_boosting().regressor.fit(fit, fit["price"])
    mae = mean_absolute_error(valid["price"], without_log.predict(valid))
    rows.append({"famille retirée": "(sans log)", "MAE (EUR)": mae, "hausse (EUR)": mae - reference})

    pd.DataFrame(rows).round(2).to_csv(REPORTS_DIR / "ablation.csv", index=False)


if __name__ == "__main__":
    main()
