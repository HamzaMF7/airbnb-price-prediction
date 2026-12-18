"""Chargement et nettoyage : des 16 fichiers bruts à un tableau propre.

Usage : python -m src.cleaning
"""

import pandas as pd

from src.config import PROCESSED_DIR, SOURCES
from src.download import raw_path

# Colonnes conservées. Tout ce qui contient ou dérive du prix est exclu
# (price_quote_total_price, price_quote_price_per_night, price_quote_raw,
# estimated_revenue_l365d) : le garder reviendrait à donner la réponse au modèle.
COLUMNS = [
    "id", "host_id", "name", "description",
    "neighbourhood_cleansed", "latitude", "longitude",
    "property_type", "room_type", "accommodates", "bathrooms_text", "bedrooms", "beds",
    "amenities", "price", "price_quote_checkin_date", "price_quote_checkout_date",
    "minimum_nights", "host_is_superhost", "hosts_time_as_host_years",
    "calculated_host_listings_count", "number_of_reviews", "reviews_per_month",
    "review_scores_rating", "review_scores_cleanliness", "review_scores_location",
    "review_scores_value",
]

# Bornes de prix par nuit. En dessous : erreurs de saisie. Au-dessus : prix
# « dissuasifs » (annonce bloquée à 70 000 EUR) ou biens de très grand luxe.
MIN_PRICE = 15
MAX_PRICE = 1500


def load_raw() -> pd.DataFrame:
    """Empile les 16 fichiers en ajoutant la ville et la date de collecte."""
    frames = []
    for city, source in SOURCES.items():
        for date in source["dates"]:
            frame = pd.read_csv(
                raw_path(city, date), usecols=lambda c: c in COLUMNS, low_memory=False
            )
            frames.append(frame.assign(city=city, snapshot=date))
    return pd.concat(frames, ignore_index=True)


def parse_price(price: pd.Series) -> pd.Series:
    """'$1,234.50' -> 1234.5 (on retire le symbole ET le séparateur de milliers)."""
    return pd.to_numeric(price.astype("string").str.replace(r"[^\d.]", "", regex=True))


def parse_bathrooms(text: pd.Series) -> pd.Series:
    """'1.5 shared baths' -> 1.5 ; 'Half-bath' -> 0.5."""
    text = text.astype("string").str.lower()
    number = pd.to_numeric(text.str.extract(r"(\d+\.?\d*)")[0])
    return number.mask(number.isna() & text.str.contains("half", na=False), 0.5).astype(float)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nettoie les données et renvoie (tableau propre, journal des lignes retirées)."""
    log = [("Lignes brutes (16 fichiers)", len(raw))]

    df = raw.drop_duplicates(["id", "snapshot"])
    log.append(("Après suppression des doublons", len(df)))

    df = df.assign(price=parse_price(df["price"])).dropna(subset=["price"])
    log.append(("Avec un prix affiché", len(df)))

    checkin = pd.to_datetime(df["price_quote_checkin_date"])
    checkout = pd.to_datetime(df["price_quote_checkout_date"])
    df = df.assign(checkin=checkin, nights=(checkout - checkin).dt.days)
    df = df.dropna(subset=["nights"])
    log.append(("Avec un séjour connu", len(df)))

    df = df[df["price"].between(MIN_PRICE, MAX_PRICE)]
    log.append((f"Prix entre {MIN_PRICE} et {MAX_PRICE} EUR", len(df)))

    df = df.assign(
        bathrooms=parse_bathrooms(df["bathrooms_text"]),
        shared_bath=df["bathrooms_text"].str.contains("shared", case=False, na=False).astype(int),
        host_is_superhost=df["host_is_superhost"].map({"t": 1.0, "f": 0.0}),
    ).drop(columns=["bathrooms_text", "price_quote_checkin_date", "price_quote_checkout_date"])

    journal = pd.DataFrame(log, columns=["étape", "lignes"])
    journal["retirées"] = -journal["lignes"].diff().fillna(0).astype(int)
    return df.reset_index(drop=True), journal


def main() -> None:
    df, journal = clean(load_raw())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_DIR / "listings_clean.parquet")
    journal.to_csv(PROCESSED_DIR / "cleaning_log.csv", index=False)
    print(journal.to_string(index=False))
    print(f"{df['id'].nunique()} logements distincts")


if __name__ == "__main__":
    main()
