# Prédire le prix d'un logement Airbnb

**Membres du groupe :** Aya BOUDAD, Monica RADIFERA RASAMOELIJAONA, Hamza MAEROF

Projet IA : estimer un prix par nuit aussi proche que possible de celui affiché sur Airbnb, à **Bordeaux, Lyon, Paris et au Pays basque**.

## Lancer l’application

Depuis la racine du dépôt, avec Python 3.12 ou 3.13 sous Windows (PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Sous macOS ou Linux :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Ouvrir l’adresse locale affichée dans le terminal (généralement `http://localhost:8501`).
Le dépôt contient le modèle entraîné `models/best_model.joblib`. Pour essayer l’application, cliquez sur **Estimer le prix** avec les valeurs préremplies pour Lyon, puis passez de **2** à **30** nuits et relancez l’estimation. Le résultat est affiché en euros par nuit.

Les coordonnées proposées correspondent au quartier ou à la commune par défaut. Pour préciser la localisation ou changer la date du devis, ouvrez **Quartier, coordonnées et autres détails**. Le modèle utilise la date du devis pour calculer le délai avant l’arrivée.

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

Ce tableau reprend les rapports de l’étude. Le modèle inclus avec l’application a été réentraîné avec le même découpage et obtient **55,6 € de MAE** sur les 37 852 lignes de test.

## Organisation

```
├── app.py                interface Streamlit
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
├── models/               modèle LightGBM utilisé par l’application
└── data/                 données à régénérer localement
```

## Reproduire

Après avoir installé les dépendances, utilisez le Python de l’environnement virtuel. Sous Windows, remplacez `python` par `.\.venv\Scripts\python.exe` si l’environnement est inactif.

```bash
python -m src.download   # 16 fichiers, environ 200 Mo
python -m src.cleaning   # tableau propre
python -m src.train      # réentraîne tous les modèles et régénère les rapports

python -m src.tune       # facultatif : réglages, environ 8 min
python -m src.ablation   # facultatif : environ 10 min
python -m pytest
```

Pour régénérer uniquement le fichier du modèle utilisé par l’application, exécutez `python -m src.train --model-only` après le téléchargement et le nettoyage.

Puis ouvrir les notebooks avec `jupyter lab`.

## Choix principaux

| Choix | Raison |
|---|---|
| Écarter décembre 2025 | Aucun prix dans ces 4 fichiers |
| Utiliser la durée et la date du séjour | Le prix relevé est un devis pour des dates précises ; sans elles, l'erreur augmente de 5,2 € |
| Garder les prix de 15 à 1 500 € | Retire 1,3 % des lignes : erreurs de saisie et prix dissuasifs |
| Exclure les montants du devis et `estimated_revenue_l365d` | Ces colonnes contiennent le prix ou en dérivent (fuite de données) |
| Séparer train et test par logement | Un logement apparaît jusqu'à 3 fois |
| Entraîner sur log(prix) | Réduit l'erreur de 3,0 € |

## Limites

- Le modèle estime le prix **affiché**, pas le prix optimal ni le prix payé.
- L'erreur moyenne monte à **98 €** pour les logements sans avis et à **175 €** au-dessus de 400 €.
- Les photos et le standing ne sont pas pris en compte.

## Source

Données : [Inside Airbnb](https://insideairbnb.com/get-the-data/), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
