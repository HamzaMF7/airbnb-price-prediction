"""Choix des réglages de LightGBM par validation croisée sur le train seul.

Usage : python -m src.tune
"""

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation import split_by_group
from src.features import add_features
from src.models import gradient_boosting

GRID = [
    {"num_leaves": leaves, "learning_rate": rate, "n_estimators": trees}
    for leaves, rate, trees in [
        (31, 0.08, 1000), (127, 0.08, 500), (127, 0.04, 1000),
        (255, 0.04, 500), (255, 0.04, 900), (255, 0.02, 1800), (511, 0.04, 600),
    ]
]


def main() -> None:
    df = add_features(pd.read_parquet(PROCESSED_DIR / "listings_clean.parquet"))
    train, _ = split_by_group(df)  # le test n'est jamais utilisé ici
    rows = []
    for params in GRID:
        errors = []
        for fit, valid in GroupKFold(n_splits=3).split(train, groups=train["id"]):
            fit, valid = train.iloc[fit], train.iloc[valid]
            model = gradient_boosting(**params).fit(fit, fit["price"])
            errors.append(mean_absolute_error(valid["price"], model.predict(valid)))
        rows.append({**params, "MAE validation (EUR)": sum(errors) / len(errors)})
        print(rows[-1], flush=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).sort_values("MAE validation (EUR)").round(2).to_csv(
        REPORTS_DIR / "tuning.csv", index=False
    )


if __name__ == "__main__":
    main()
