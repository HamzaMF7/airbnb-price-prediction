"""Télécharge tous les listings.csv.gz (4 villes x 4 dates).

Usage : python -m src.download
"""

import gzip
import shutil
import urllib.request
from pathlib import Path

from src.config import BASE_URL, RAW_DIR, SOURCES


def raw_path(city: str, date: str) -> Path:
    return RAW_DIR / city / f"{date}_listings.csv.gz"


def download_file(url: str, target: Path) -> None:
    """Télécharge vers un fichier temporaire, vérifie le gzip, puis renomme."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=300) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out)
    with gzip.open(partial) as archive:  # lève une erreur si le fichier est tronqué
        while archive.read(1 << 20):
            pass
    partial.replace(target)


def download_all() -> None:
    for city, source in SOURCES.items():
        for date in source["dates"]:
            target = raw_path(city, date)
            if target.exists():
                print(f"déjà présent  {city:12} {date}")
                continue
            download_file(f"{BASE_URL}/{source['path']}/{date}/data/listings.csv.gz", target)
            print(f"téléchargé    {city:12} {date}  {target.stat().st_size / 1e6:5.1f} Mo")


if __name__ == "__main__":
    download_all()
