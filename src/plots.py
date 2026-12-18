"""Style commun à toutes les figures : gris par défaut, rouge pour le message."""

import matplotlib.pyplot as plt

from src.config import FIGURES_DIR

ACCENT = "#D9434E"
INK = "#1F3A4D"
CONTEXT = "#A9B4BC"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": CONTEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": "#E6EAED", "axes.axisbelow": True,
    })


def barh(ax, values, highlight=(), fmt="{:.0f}"):
    """Barres horizontales étiquetées ; `highlight` liste les barres en rouge."""
    colors = [ACCENT if name in highlight else CONTEXT for name in values.index]
    bars = ax.barh(values.index.astype(str), values, color=colors, height=0.65)
    ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=4)
    ax.invert_yaxis()
    ax.grid(False)
    ax.xaxis.set_visible(False)
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(left=False)


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png")
