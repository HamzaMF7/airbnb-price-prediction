"""Chemins, sources de données et constantes partagées par tout le projet."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

BASE_URL = "https://data.insideairbnb.com/france"

# Les 4 dates publiées par Inside Airbnb pour chaque ville (relevé : décembre 2026).
# Le site ne conserve qu'environ 12 mois d'historique.
SOURCES = {
    "bordeaux": {
        "path": "nouvelle-aquitaine/bordeaux",
        "dates": ["2025-12-22", "2026-03-25", "2026-06-22", "2026-09-17"],
    },
    "lyon": {
        "path": "auvergne-rhone-alpes/lyon",
        "dates": ["2025-12-22", "2026-03-25", "2026-06-22", "2026-09-17"],
    },
    "paris": {
        "path": "ile-de-france/paris",
        "dates": ["2025-12-13", "2026-03-21", "2026-06-16", "2026-09-16"],
    },
    "pays-basque": {
        "path": "pyr%C3%A9n%C3%A9es-atlantiques/pays-basque",
        "dates": ["2025-12-25", "2026-03-26", "2026-06-23", "2026-09-19"],
    },
}

CITY_LABELS = {
    "bordeaux": "Bordeaux",
    "lyon": "Lyon",
    "paris": "Paris",
    "pays-basque": "Pays basque",
}

RANDOM_STATE = 42
