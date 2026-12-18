# Prédire le prix d'un logement Airbnb

**Membres du groupe :** Aya BOUDAD, Monica RADIFERA RASAMOELIJAONA, Hamza MAEROF

Projet IA : estimer un prix par nuit aussi proche que possible de celui affiché sur Airbnb, à **Bordeaux, Lyon, Paris et au Pays basque**.

## Résultat

Mesuré sur 37 852 lignes de logements jamais vus par le modèle :

| Modèle | Erreur moyenne (MAE) | Erreur médiane | R² |
|---|---:|---:|---:|
| Prix médian de la ville | 123,9 € | 70,0 € | -0,02 |
| Régression linéaire simple | 115,9 € | 79,0 € | 0,28 |
| Régression linéaire multiple | 115,5 € | 78,5 € | 0,29 |
| Régression linéaire complète | 77,6 € | 40,5 € | 0,49 |
| Random Forest | 61,4 € | 30,0 € | 0,68 |
| **LightGBM (retenu)** | **55,7 €** | **27,0 €** | **0,74** |

## Organisation

```
├── notebooks/            à lire dans l'ordre
│   ├── 01_collecte_et_exploration.ipynb
│   ├── 02_nettoyage_et_variables.ipynb
│   ├── 03_modelisation.ipynb
│   └── 04_interpretation_et_demo.ipynb
├── src/                  code réutilisé par les notebooks
│   ├── config.py         villes, dates, chemins
│   ├── download.py       téléchargement des 16 fichiers
│   ├── cleaning.py       nettoyage
│   ├── features.py       création des variables
│   ├── models.py         définition des modèles
│   ├── evaluation.py     séparation train/test et mesures
│   ├── tune.py           réglage de LightGBM
│   ├── train.py          entraînement et comparaison
│   ├── ablation.py       utilité de chaque famille de variables
│   ├── predict.py        estimation d'un nouveau logement
│   └── plots.py          style des figures
├── tests/                tests automatiques
├── reports/              résultats (CSV) et figures
└── data/, models/        régénérés localement, non versionnés
```

## Reproduire

Python 3.12 recommandé.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.download   # 16 fichiers, environ 200 Mo
python -m src.cleaning   # tableau propre
python -m src.train      # entraînement, environ 7 min sur 8 cœurs

python -m src.tune       # facultatif : réglages, environ 8 min
python -m src.ablation   # facultatif : environ 10 min
pytest                   # tests
```

Puis ouvrir les notebooks avec `jupyter lab`.

## Choix principaux

| Choix | Raison |
|---|---|
| Écarter décembre 2025 | Aucun prix dans ces 4 fichiers |
| Utiliser la durée et la date du séjour | Le prix relevé est un devis pour des dates précises ; sans elles, l'erreur augmente de 5,2 € |
| Garder les prix de 15 à 1 500 € | Retire 1,3 % des lignes : erreurs de saisie et prix dissuasifs |
| Exclure `price_quote_*` et `estimated_revenue_l365d` | Ces colonnes contiennent la réponse (fuite de données) |
| Séparer train et test par logement | Un logement apparaît jusqu'à 3 fois |
| Entraîner sur log(prix) | Réduit l'erreur de 3,0 € |

## Limites

- Le modèle estime le prix **affiché**, pas le prix optimal ni le prix payé.
- L'erreur moyenne monte à **98 €** pour les logements sans avis et à **175 €** au-dessus de 400 €.
- Les photos et le standing ne sont pas pris en compte.

## Source

Données : [Inside Airbnb](https://insideairbnb.com/get-the-data/), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
