"""Gaya grafik dan penyimpanan gambar."""
import matplotlib.pyplot as plt

from src.data_preprocessing import ROOT

FIG = ROOT / "results" / "figures"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25})


def savefig(name):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=150)
