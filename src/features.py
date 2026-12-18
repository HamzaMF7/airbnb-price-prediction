"""Construction des variables explicatives à partir du tableau nettoyé."""

import json

import numpy as np
import pandas as pd

# Équipements retenus : {variable: motif recherché dans la liste d'équipements}.
AMENITIES = {
    "has_ac": r"air conditioning|\bac\b",
    "has_pool": r"(?<!carpool)\bpool\b(?! table)",
    "has_hot_tub": r"hot tub|jacuzzi",
    "has_sauna": r"sauna",
    "has_gym": r"\bgym\b",
    "has_elevator": r"elevator",
    "has_parking_on_site": r"parking on premises|parking garage on premises",
    "has_dishwasher": r"dishwasher",
    "has_washer": r"\bwasher\b",
    "has_dryer": r"(?<!hair )\bdryer\b",
    "has_tv": r"\btv\b",
    "has_outdoor": r"balcony|patio|backyard|terrace",
    "has_bbq": r"bbq",
    "has_fireplace": r"fireplace",
    "has_view": r"view",
    "has_waterfront": r"waterfront|beach access|beachfront",
    "has_workspace": r"dedicated workspace",
    "has_crib": r"crib",
    "has_kitchen": r"\bkitchen\b",
    "has_bathtub": r"bathtub",
    "has_breakfast": r"breakfast",
    "has_self_checkin": r"self check-in",
    "has_long_term": r"long term stays",
    "has_pets": r"pets allowed",
}

# Place de référence de chaque ville, pour mesurer une distance au centre.
CITY_CENTERS = {
    "bordeaux": (44.8412, -0.5744),     # Place de la Comédie
    "lyon": (45.7578, 4.8320),          # Place Bellecour
    "paris": (48.8606, 2.3376),         # Louvre
    "pays-basque": (43.4832, -1.5586),  # Grande Plage de Biarritz
}

CATEGORICAL = ["city", "neighbourhood_cleansed", "property_type", "room_type"]

NUMERIC = [
    "latitude", "longitude", "distance_center_km",
    "accommodates", "bedrooms", "beds", "bathrooms", "shared_bath",
    "amenities_count", *AMENITIES,
    "nights", "checkin_month", "checkin_weekday", "lead_days", "minimum_nights",
    "host_is_superhost", "hosts_time_as_host_years", "calculated_host_listings_count",
    "number_of_reviews", "reviews_per_month", "review_scores_rating",
    "review_scores_cleanliness", "review_scores_location", "review_scores_value",
]

EARTH_RADIUS_KM = 6371.0


def distance_km(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau (formule de haversine)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute équipements, distance au centre et variables de séjour.

    Aucune de ces variables n'utilise le prix : l'étape peut donc être faite
    avant la séparation train/test sans risque de fuite.
    """
    df = df.copy()

    amenities = df["amenities"].fillna("[]").map(json.loads)
    df["amenities_count"] = amenities.str.len()
    text = amenities.str.join(" | ").str.lower()
    for column, pattern in AMENITIES.items():
        df[column] = text.str.contains(pattern, regex=True).astype(int)

    centers = df["city"].map(CITY_CENTERS)
    df["distance_center_km"] = distance_km(
        df["latitude"], df["longitude"], centers.str[0].astype(float), centers.str[1].astype(float)
    )

    df["checkin_month"] = df["checkin"].dt.month
    df["checkin_weekday"] = df["checkin"].dt.weekday
    df["lead_days"] = (df["checkin"] - pd.to_datetime(df["snapshot"])).dt.days
    return df
