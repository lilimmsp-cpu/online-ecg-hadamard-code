"""Статичні графіки для публікації (results/*.png) з кешованих результатів.

Запуск: venv\\Scripts\\python -m src.make_figures
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ecebe8", "savefig.dpi": 300})


def main() -> None:
    """Будує рис. «точність/EER по чанках» і «розподіл відстаней + DET»."""
    df = pd.read_csv(C.RESULTS_DIR / "chunk_metrics_all_seeds.csv")
    g = df.groupby("chunk")
    m, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
    x = m.index.to_numpy()

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].errorbar(x, 100 * m.rank1, 100 * sd.rank1, color=BLUE, marker="o", capsize=3, label="Наш (± SD, 10 seed)")
    ax[0].axhline(99.15, color=GRAY, ls=":", label="Стаття, фін. раунд (99.15%)")
    ax[0].set(xlabel="Раунд (чанк)", ylabel="Rank-1, %", ylim=(0, 100), xticks=x, title="Ідентифікація")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].errorbar(x, 100 * m.eer, 100 * sd.eer, color=ORANGE, marker="o", capsize=3, label="Наш (± SD, 10 seed)")
    ax[1].axhline(0.64, color=GRAY, ls=":", label="Стаття (0.64%)")
    ax[1].set(xlabel="Раунд (чанк)", ylabel="EER, %", xticks=x, title="Верифікація")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "fig_chunks_rank1_eer.png")

    z = np.load(C.CACHE_DIR / f"main_seed{C.SEED}.npz")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    bins = np.linspace(min(z["genuine"].min(), z["impostor"].min()), np.percentile(z["impostor"], 99.5), 50)
    ax[0].hist(z["impostor"], bins, density=True, color=ORANGE, alpha=0.5, label="Impostor")
    ax[0].hist(z["genuine"], bins, density=True, color=BLUE, alpha=0.6, label="Genuine")
    ax[0].axvline(float(z["eer_thr"]), color="#52514e", ls="--", label="Поріг EER")
    ax[0].set(xlabel="Евклідова відстань", ylabel="Щільність", title=f"Розподіл відстаней (seed {C.SEED})")
    ax[0].legend(fontsize=8)
    eps = 1e-4
    ax[1].loglog(100 * np.clip(z["far"], eps, 1), 100 * np.clip(z["frr"], eps, 1), color=BLUE)
    ax[1].plot(100 * float(z["eer"]), 100 * float(z["eer"]), "o", color=ORANGE,
               label=f"EER = {100 * float(z['eer']):.2f}%")
    ax[1].set(xlabel="FAR, %", ylabel="FRR, %", title="DET-крива")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "fig_distances_det.png")
    print("Збережено results/fig_chunks_rank1_eer.png і results/fig_distances_det.png")


if __name__ == "__main__":
    main()
