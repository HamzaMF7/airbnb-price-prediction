"""Interface Streamlit pour l'estimation du prix par nuit."""

from datetime import date

import joblib
import streamlit as st

from src.config import CITY_LABELS, MODELS_DIR, SOURCES
from src.features import CITY_CENTERS
from src.predict import estimate_price


MODEL_PATH = MODELS_DIR / "best_model.joblib"

# Les coordonnées de Lyon reproduisent le logement du notebook de démonstration.
LOCATIONS = {
    "lyon": ("2e Arrondissement", 45.754, 4.830),
    "bordeaux": ("Centre ville (Bordeaux)", *CITY_CENTERS["bordeaux"]),
    "paris": ("Louvre", *CITY_CENTERS["paris"]),
    "pays-basque": ("Biarritz", *CITY_CENTERS["pays-basque"]),
}
PROPERTY_TYPES = {
    "Appartement entier": ("Entire rental unit", "Entire home/apt"),
    "Maison entière": ("Entire home", "Entire home/apt"),
    "Appartement entier en résidence": ("Entire condo", "Entire home/apt"),
    "Maison d’hôtes entière": ("Entire guesthouse", "Entire home/apt"),
    "Chambre privée dans un appartement": ("Private room in rental unit", "Private room"),
    "Chambre privée dans une maison": ("Private room in home", "Private room"),
    "Chambre privée chez l’habitant avec petit-déjeuner": ("Private room in bed and breakfast", "Private room"),
    "Chambre partagée dans un appartement": ("Shared room in rental unit", "Shared room"),
    "Chambre partagée en auberge": ("Shared room in hostel", "Shared room"),
    "Chambre d’hôtel": ("Room in hotel", "Hotel room"),
}
AMENITIES = {
    "Wi-Fi": "Wifi",
    "Cuisine": "Kitchen",
    "Lave-linge": "Washer",
    "Télévision": "TV",
    "Ascenseur": "Elevator",
    "Sèche-cheveux": "Hair dryer",
    "Linge de lit": "Bed linens",
    "Climatisation": "Air conditioning",
    "Parking sur place": "Free parking on premises",
    "Terrasse": "Patio",
    "Piscine": "Pool",
    "Espace de travail": "Dedicated workspace",
}
DEMO_AMENITIES = list(AMENITIES)[:7]


@st.cache_resource
def load_model(path, modified_at):
    """Charge une fois le modèle et recharge le fichier s'il a été remplacé."""
    return joblib.load(path)


def main():
    st.set_page_config(page_title="Prix par nuit · Airbnb", layout="centered")
    st.title("Estimer le prix d’une nuit Airbnb")
    st.write("Renseignez le logement et les dates du séjour pour estimer le prix affiché en euros par nuit.")

    model_available = MODEL_PATH.is_file()
    if not model_available:
        st.warning(
            "Le modèle est absent. Depuis la racine du dépôt, lancez "
            "`python -m src.download`, `python -m src.cleaning`, puis "
            "`python -m src.train --model-only`. Actualisez ensuite cette page."
        )

    city = st.selectbox("Ville ou zone", list(LOCATIONS), format_func=CITY_LABELS.__getitem__)
    default_neighbourhood, default_latitude, default_longitude = LOCATIONS[city]
    reference = date.fromisoformat(SOURCES[city]["dates"][-1])

    with st.form(f"listing_{city}"):
        st.subheader("Séjour")
        arrival_column, nights_column = st.columns(2)
        checkin = arrival_column.date_input(
            "Date d’arrivée", date(2026, 10, 9), min_value=date(2000, 1, 1), format="DD/MM/YYYY"
        )
        nights = nights_column.number_input("Nombre de nuits", min_value=1, value=2)

        st.subheader("Logement")
        property_type, room_type = PROPERTY_TYPES[
            st.selectbox("Type de logement", list(PROPERTY_TYPES))
        ]
        capacity_column, bedrooms_column, beds_column = st.columns(3)
        capacity = capacity_column.number_input("Voyageurs", min_value=1, value=4)
        bedrooms = bedrooms_column.number_input("Chambres", min_value=0, value=1)
        beds = beds_column.number_input("Lits", min_value=0, value=2)
        amenities = st.multiselect("Équipements", list(AMENITIES), default=DEMO_AMENITIES)

        with st.expander("Quartier, coordonnées et autres détails"):
            neighbourhood = st.text_input("Quartier ou commune", default_neighbourhood)
            latitude_column, longitude_column = st.columns(2)
            latitude = latitude_column.number_input(
                "Latitude", min_value=-90.0, max_value=90.0, value=default_latitude, format="%.4f"
            )
            longitude = longitude_column.number_input(
                "Longitude", min_value=-180.0, max_value=180.0, value=default_longitude, format="%.4f"
            )
            st.caption("Si vous changez le quartier ou la commune, renseignez aussi les coordonnées.")
            reference = st.date_input(
                "Date du devis", reference, min_value=date(2000, 1, 1), format="DD/MM/YYYY",
                help="Date à laquelle le prix est estimé. Elle sert à calculer le délai avant l’arrivée.",
            )
            bath_column, minimum_column = st.columns(2)
            bathrooms = bath_column.number_input("Salles de bain", min_value=0.0, value=1.0, step=0.5)
            minimum_nights = minimum_column.number_input("Séjour minimum", min_value=1, value=1)
            reviews_column, host_column = st.columns(2)
            reviews = reviews_column.number_input("Nombre d’avis", min_value=0, value=0)
            listings = host_column.number_input("Annonces de l’hôte", min_value=1, value=1)
            shared_bath = st.checkbox("Salle de bain partagée")
            superhost = st.checkbox("Superhôte")

        submitted = st.form_submit_button("Estimer le prix", type="primary", disabled=not model_available)

    st.caption("Le formulaire est prérempli avec un exemple historique. Les résultats dépendent du logement et des dates saisis.")
    if not submitted:
        return
    if reference > checkin or nights < minimum_nights:
        st.error("Vérifiez que l’arrivée suit ou coïncide avec le devis et que la durée respecte le séjour minimum.")
        return

    listing = {
        "city": city,
        "snapshot": reference,
        "neighbourhood_cleansed": neighbourhood.strip() or default_neighbourhood,
        "latitude": latitude,
        "longitude": longitude,
        "property_type": property_type,
        "room_type": room_type,
        "accommodates": capacity,
        "bedrooms": bedrooms,
        "beds": beds,
        "bathrooms": bathrooms,
        "shared_bath": int(shared_bath),
        "amenities": [AMENITIES[name] for name in amenities],
        "checkin": checkin,
        "nights": nights,
        "minimum_nights": minimum_nights,
        "number_of_reviews": reviews,
        "calculated_host_listings_count": listings,
        "host_is_superhost": int(superhost),
    }

    try:
        model = load_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
    except FileNotFoundError:
        st.error("Le fichier du modèle n’est plus disponible. Rechargez la page après l’avoir restauré.")
        return
    price = estimate_price(listing, model)
    formatted_price = f"{price:,.2f}".replace(",", " ").replace(".", ",")
    st.metric("Prix affiché estimé", f"{formatted_price} € / nuit")
    st.caption("L’estimation est indicative. Les photos et le standing ne sont pas pris en compte.")


if __name__ == "__main__":
    main()
