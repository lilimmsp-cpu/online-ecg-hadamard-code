"""Рисунки для наукового звіту (results/figures/*.png, 300 dpi) з кешованих результатів.

Запуск (після src.run_experiment і src.identification):
    venv\\Scripts\\python -m src.make_figures
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from scipy.stats import spearmanr

from . import config as C
from .features import lbp_codes, mrlbp
from .model import hadamard_codes
from .preprocessing import pan_tompkins

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
GRAY, LIGHT, INK, RED = "#8a8984", "#c3c2b7", "#52514e", "#e34948"
TYPE_COLOR = {"N": BLUE, "L": ORANGE, "R": AQUA, "/": YELLOW, "A": MAGENTA}
TYPE_UA = {"N": "норма (N)", "L": "блокада ЛНПГ (L)", "R": "блокада ПНПГ (R)", "/": "стимульований (/)",
           "A": "передсердна ЕС (A)"}
FIG = C.RESULTS_DIR / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ecebe8", "grid.linewidth": 0.6, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titlesize": 10, "legend.frameon": False})


def name(s) -> str:
    """Підпис пацієнта (201 і 202 — одна людина)."""
    return "201+202" if int(s) == 201 else str(int(s))


def save(fig, fname: str) -> None:
    """Зберігає рисунок і закриває його."""
    fig.savefig(FIG / fname)
    plt.close(fig)
    print("  ", fname)


def tb_ms():
    """Вісь часу серцевого циклу в мс відносно R-піку."""
    return (np.arange(C.BEAT_LEN) - C.BEAT_PRE) / C.FS * 1000


# ------------------------------------------------------------------------------------------------
def fig_pipeline():
    """Рис. 1. Схема пайплайна."""
    steps = [("ЕКГ MIT-BIH\n48 записів, 360 Гц", LIGHT), ("Фільтрація\nмедіанні 200/600 мс\n+ НЧ 40 Гц", LIGHT),
             ("R-піки\nPan-Tompkins", LIGHT), ("Цикли\n260 точок", LIGHT),
             ("1DMRLBP\nm = 832", "#cde2fb"), ("Онлайн-навчання W\n5 чанків, коди\nАдамара 128×128", "#cde2fb"),
             ("Ідентифікація\nевклідова відстань\nXᵀW → еталони", "#cde2fb")]
    fig, ax = plt.subplots(figsize=(11, 1.6))
    ax.set_axis_off()
    w, gap = 1.5, 0.25
    for i, (t, c) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec=INK, lw=0.8))
        ax.text(x + w / 2, 0.5, t, ha="center", va="center", fontsize=7)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap, 0.5), (x, 0.5), arrowstyle="-|>", mutation_scale=10, color=INK))
    ax.set_xlim(-0.05, len(steps) * (w + gap))
    ax.set_ylim(-0.1, 1.1)
    save(fig, "fig01_pipeline.png")


def fig_preprocessing(sig):
    """Рис. 2. Попередня обробка та детекція R-піків (запис 105 — шумний, з дрейфом)."""
    rec = "105"
    raw, base, filt = sig[rec]
    t = np.arange(len(raw)) / C.FS
    r = pan_tompkins(filt.astype(float))
    fig, ax = plt.subplots(2, 1, figsize=(8, 3.6), sharex=True)
    ax[0].plot(t, raw, color=GRAY, lw=0.7, label="Сирий сигнал")
    ax[0].plot(t, base, color=ORANGE, lw=1.5, label="Оцінка базової лінії")
    ax[0].set(ylabel="мВ", title=f"(а) Запис {rec}: сирий сигнал і дрейф ізолінії")
    ax[0].legend(loc="upper right", ncol=2)
    ax[1].plot(t, filt, color=BLUE, lw=0.7, label="Після фільтрації")
    ax[1].plot(t[r], filt[r], "v", color=ORANGE, ms=5, label="R-піки (Pan-Tompkins)")
    ax[1].set(xlabel="Час, с", ylabel="мВ", title="(б) Після видалення дрейфу та НЧ-фільтра 40 Гц")
    ax[1].legend(loc="upper right", ncol=2)
    fig.tight_layout()
    save(fig, "fig02_preprocessing.png")


def fig_heartbeats(M):
    """Рис. 3. Серцеві цикли і еталони для пацієнтів із різною морфологією."""
    t = tb_ms()
    pats = [(100, "N"), (109, "L"), (118, "R"), (107, "/")]
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True)
    for a, (s, ty) in zip(ax, pats):
        for b in M["beats_tr"][M["ytr"] == s]:
            a.plot(t, b, color=LIGHT, lw=0.8)
        for b in M["beats_te"][M["yte"] == s]:
            a.plot(t, b, color=TYPE_COLOR[ty], lw=0.7, alpha=0.6)
        a.plot(t, M["beats_tr"][M["ytr"] == s].mean(0), color=INK, lw=1.8)
        a.set(title=f"Пацієнт {s}: {TYPE_UA[ty]}", xlabel="мс від R-піку")
    ax[0].set_ylabel("мВ")
    ax[0].plot([], [], color=LIGHT, label="навчальні (7)")
    ax[0].plot([], [], color=BLUE, label="тестові (5)")
    ax[0].plot([], [], color=INK, lw=1.8, label="еталон (середній)")
    ax[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig03_heartbeats.png")


def fig_mrlbp(M):
    """Рис. 4. Дескриптор 1DMRLBP."""
    beat = M["beats_tr"][M["ytr"] == 100][0].astype(float)
    fig = plt.figure(figsize=(10, 4.2))
    gs = fig.add_gridspec(2, len(C.LBP_D), height_ratios=[1, 1.1], hspace=0.6)
    for i, d in enumerate(C.LBP_D):
        a = fig.add_subplot(gs[0, i])
        h = np.bincount(lbp_codes(beat, C.LBP_P, d), minlength=2 ** C.LBP_P)
        a.bar(range(len(h)), h, color=BLUE, width=0.8)
        a.set(title=f"d = {d}", xlabel="LBP-код", xticks=[0, 5, 10, 15])
        if i == 0:
            a.set_ylabel("к-сть точок")
    a = fig.add_subplot(gs[1, :])
    v = mrlbp(beat)
    a.plot(v, color=BLUE, lw=0.7)
    blk = 2 ** C.LBP_P * C.LBP_WINDOWS
    for i, d in enumerate(C.LBP_D):
        if i:
            a.axvline(i * blk, color=INK, lw=0.8)
        a.text((i + 0.5) * blk, v.max() * 1.02, f"d = {d}", ha="center")
    a.set(xlabel=f"Індекс ознаки (m = {len(v)} = {len(C.LBP_D)} роздільності × {C.LBP_WINDOWS} вікон × "
                 f"{2 ** C.LBP_P} кодів)", ylabel="частка", xlim=(0, len(v)))
    fig.suptitle(f"(а) гістограми 1D-LBP (p = {C.LBP_P}) одного циклу пацієнта 100; (б) повний вектор 1DMRLBP",
                 y=0.99, fontsize=10)
    save(fig, "fig04_mrlbp.png")


def fig_hadamard(M):
    """Рис. 5. Матриця Адамара та ортогональність призначених кодів."""
    H = hadamard_codes(C.HADAMARD_ORDER)
    cols = M["code_cols"][np.argsort(M["code_subjects"])]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    ax[0].imshow(H, cmap=matplotlib.colors.ListedColormap([RED, BLUE]), interpolation="nearest")
    ax[0].set(title="(а) Матриця Адамара 128×128 (±1)", xlabel="стовпець (код)", ylabel="розряд")
    ax[0].grid(False)
    G = H[:, cols].T @ H[:, cols] / C.HADAMARD_ORDER
    im = ax[1].imshow(G, cmap="Blues", vmin=0, vmax=1)
    ax[1].set(title="(б) hᵢᵀhⱼ / r для 47 призначених кодів", xlabel="пацієнт", ylabel="пацієнт")
    ax[1].grid(False)
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    save(fig, "fig05_hadamard.png")


def fig_chunks(df):
    """Рис. 6. Rank-1 та EER по чанках (10 seed)."""
    g = df.groupby("chunk")
    m, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
    x = m.index.to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].errorbar(x, 100 * m.rank1, 100 * sd.rank1, color=BLUE, marker="o", capsize=3,
                   label="еталони з усієї train")
    ax[0].errorbar(x, 100 * m.rank1_seen_gallery, 100 * sd.rank1_seen_gallery, color=AQUA, marker="s",
                   capsize=3, ls="--", label="еталони лише з побачених")
    ax[0].axhline(99.15, color=GRAY, ls=":", label="стаття (99.15 %)")
    ax[0].set(xlabel="Чанк (раунд)", ylabel="Rank-1, %", ylim=(0, 100), xticks=x, title="(а) Ідентифікація")
    ax[0].legend(loc="lower right", fontsize=7)
    ax[1].errorbar(x, 100 * m.eer, 100 * sd.eer, color=ORANGE, marker="o", capsize=3, label="наш")
    ax[1].axhline(0.64, color=GRAY, ls=":", label="стаття (0.64 %)")
    ax[1].set(xlabel="Чанк (раунд)", ylabel="EER, %", xticks=x, ylim=(0, None), title="(б) Верифікація")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig06_chunks.png")


def fig_distances(M):
    """Рис. 7. Розподіл відстаней, ROC і DET (seed 0)."""
    gen, imp, thr = M["genuine"], M["impostor"], float(M["eer_thr"])
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    bins = np.linspace(min(gen.min(), imp.min()), np.percentile(imp, 99.5), 50)
    ax[0].hist(imp, bins, density=True, color=ORANGE, alpha=0.5, label=f"чужі ({len(imp)})")
    ax[0].hist(gen, bins, density=True, color=BLUE, alpha=0.6, label=f"свої ({len(gen)})")
    ax[0].axvline(thr, color=INK, ls="--", label=f"поріг EER = {thr:.2f}")
    ax[0].set(xlabel="Евклідова відстань", ylabel="щільність", title="(а) Розподіл відстаней")
    ax[0].legend(fontsize=7)
    far, frr = M["far"], M["frr"]
    ax[1].plot(100 * far, 100 * (1 - frr), color=BLUE)
    ax[1].plot([0, 100], [0, 100], color=GRAY, ls=":")
    ax[1].set(xlabel="FAR, %", ylabel="GAR = 1 − FRR, %",
              title=f"(б) ROC, AUC = {np.trapezoid(1 - frr, far):.3f}")
    e = 1e-4
    ax[2].loglog(100 * np.clip(far, e, 1), 100 * np.clip(frr, e, 1), color=BLUE)
    ax[2].plot([0.01, 100], [0.01, 100], color=GRAY, ls=":")
    ax[2].plot(100 * float(M["eer"]), 100 * float(M["eer"]), "o", color=ORANGE,
               label=f"EER = {100 * float(M['eer']):.2f} %")
    ax[2].set(xlabel="FAR, %", ylabel="FRR, %", title="(в) DET")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig07_distances_roc_det.png")


def fig_cmc(cmc):
    """Рис. 8. Крива CMC."""
    a = cmc.groupby("k").rate.agg(["mean", "std"]).loc[:20]
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.fill_between(a.index, 100 * (a["mean"] - a["std"]), 100 * (a["mean"] + a["std"]), color=BLUE, alpha=0.15,
                    lw=0)
    ax.plot(a.index, 100 * a["mean"], color=BLUE, marker="o", ms=3)
    for k in (1, 5, 10):
        ax.annotate(f"Rank-{k}: {100 * a.loc[k, 'mean']:.1f} %", (k, 100 * a.loc[k, "mean"]),
                    xytext=(6, -12), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Ранг k", ylabel="Частка ідентифікованих, %", ylim=(70, 100), xticks=[1, 5, 10, 15, 20],
           title="Крива CMC (середнє ± SD, 10 seed)")
    fig.tight_layout()
    save(fig, "fig08_cmc.png")


def fig_per_patient(pp):
    """Рис. 9. Rank-1 по кожному з 47 пацієнтів."""
    p = pp.sort_values("rank1", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    x = np.arange(len(p))
    r, sd = 100 * p.rank1.to_numpy(), 100 * p.rank1_sd_seeds.to_numpy()
    ax.bar(x, r, color=[TYPE_COLOR.get(t, GRAY) for t in p.dominant_type], width=0.75,
           yerr=[np.minimum(sd, r), np.minimum(sd, 100 - r)], error_kw=dict(ecolor=INK, lw=0.6, capsize=1.5))
    ax.axhline(100 * pp.rank1.mean(), color=INK, ls="--", lw=0.8)
    ax.text(len(p) - 0.5, 100 * pp.rank1.mean() + 1.5, f"середнє {100 * pp.rank1.mean():.1f} %", ha="right",
            fontsize=8)
    ax.set_xticks(x, p.patient, rotation=90, fontsize=7)
    ax.set(ylabel="Rank-1, % (50 запитів)", ylim=(0, 105), xlim=(-0.7, len(p) - 0.3),
           title="Rank-1 по пацієнтах (10 seed × 5 тестових циклів; риски — SD між seed)")
    handles = [Patch(color=TYPE_COLOR[t], label=TYPE_UA[t]) for t in TYPE_UA if t in set(p.dominant_type)]
    ax.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.07), fontsize=7,
              title="домінантний тип удару", title_fontsize=7)
    ax.set_title("Rank-1 по пацієнтах (10 seed × 5 тестових циклів; риски — SD між seed, обрізані до 0–100 %)",
                 pad=42)
    fig.tight_layout()
    save(fig, "fig09_per_patient_rank1.png")


def fig_margin(pp):
    """Рис. 10. Запас розділення по пацієнтах."""
    p = pp.sort_values("margin")
    fig, ax = plt.subplots(figsize=(5, 7.5))
    y = np.arange(len(p))
    ax.hlines(y, p.d_own, p.d_nearest_impostor, color=LIGHT, lw=2)
    ax.plot(p.d_own, y, "o", color=BLUE, ms=5, label="до свого еталона")
    ax.plot(p.d_nearest_impostor, y, "o", color=ORANGE, ms=5, label="до найближчого чужого")
    ax.set_yticks(y, p.patient, fontsize=7)
    ax.set(xlabel="Середня евклідова відстань", ylim=(-1, len(p)),
           title="Запас розділення по пацієнтах\n(угорі — найважчі для ідентифікації)")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=7)
    fig.tight_layout()
    save(fig, "fig10_margin.png")


def fig_confusion(conf):
    """Рис. 11. Матриця плутанини, сума по 10 seed."""
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(conf.to_numpy(), cmap="Blues", vmin=0, vmax=50)
    ax.set_xticks(range(len(conf)), conf.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(conf)), conf.index, fontsize=6)
    ax.set(xlabel="Прогноз (найближчий еталон)", ylabel="Справжній пацієнт",
           title="Матриця плутанини Rank-1, сума по 10 seed (50 запитів на рядок)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="кількість запитів")
    fig.tight_layout()
    save(fig, "fig11_confusion.png")


def fig_rank1_vs_quality(pp):
    """Рис. 12. Зв'язок Rank-1 з якістю детекції R-піків і запасом розділення."""
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    rho1, p1 = spearmanr(pp.rpeak_Se, pp.rank1)
    rho2, p2 = spearmanr(pp.margin, pp.rank1)
    for a, x, xl, rho, p in [(ax[0], 100 * pp.rpeak_Se, "Чутливість детекції R-піків, %", rho1, p1),
                             (ax[1], pp.margin, "Запас: d(чужий) − d(свій)", rho2, p2)]:
        a.scatter(x, 100 * pp.rank1, s=22, color=BLUE, edgecolor="white", lw=0.6)
        for xi, yi, n in zip(x, 100 * pp.rank1, pp.patient):
            if yi < 55 and a is ax[0]:
                a.annotate(n, (xi, yi), xytext=(3, 2), textcoords="offset points", fontsize=6, color=INK)
        a.set(xlabel=xl, ylabel="Rank-1, %", title=f"Спірмен ρ = {rho:.2f}, p = {p:.1e}")
    fig.tight_layout()
    save(fig, "fig12_rank1_vs_quality.png")
    return dict(rho_se=rho1, p_se=p1, rho_margin=rho2, p_margin=p2)


def fig_best_worst(M, pp):
    """Рис. 13. ЕКГ найкращих і найгірших пацієнтів та їхніх «двійників»."""
    t = tb_ms()
    best = pp.sort_values(["rank1", "margin"], ascending=False).head(3)
    worst = pp.sort_values(["rank1", "margin"]).head(3)
    fig, ax = plt.subplots(2, 3, figsize=(10, 5), sharey=True)
    ids = {name(s): s for s in M["e_ids"]}
    for row, sel, lab in [(0, best, "найкращі"), (1, worst, "найгірші")]:
        for a, (_, r) in zip(ax[row], sel.iterrows()):
            s = r.subject
            for b in M["beats_te"][M["yte"] == s]:
                a.plot(t, b, color="#0b0b0b", lw=0.6, alpha=0.6)
            a.plot(t, M["beats_tr"][M["ytr"] == s].mean(0), color=BLUE, lw=2, label=f"еталон {r.patient}")
            if r.most_confused_with != "—":
                o = ids[r.most_confused_with]
                a.plot(t, M["beats_tr"][M["ytr"] == o].mean(0), color=ORANGE, lw=1.6, ls="--",
                       label=f"плутається з {r.most_confused_with}")
            a.set_title(f"{lab}: {r.patient} — Rank-1 {100 * r.rank1:.0f} %", fontsize=9)
            a.legend(fontsize=6, loc="upper right")
            a.set_xlabel("мс від R-піку")
        ax[row, 0].set_ylabel("мВ")
    fig.suptitle("Тестові цикли (чорні, seed 0), еталон пацієнта і еталон пацієнта, з яким його найчастіше плутають",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "fig13_best_worst_ecg.png")


def fig_ablation(abl):
    """Рис. 14. Абляції."""
    g = abl.groupby("variant", sort=False).agg(r=("rank1", "mean"), rs=("rank1", "std"), e=("eer", "mean"),
                                               es=("eer", "std"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.6), sharey=True)
    y = np.arange(len(g))
    ax[0].barh(y, 100 * g.r, xerr=100 * g.rs, color=BLUE, height=0.6, error_kw=dict(ecolor=INK, lw=0.8))
    ax[0].axvline(99.15, color=GRAY, ls=":")
    ax[0].set(xlabel="Rank-1, %", xlim=(0, 100), title="(а) Ідентифікація (стаття — пунктир)")
    ax[1].barh(y, 100 * g.e, xerr=100 * g.es, color=ORANGE, height=0.6, error_kw=dict(ecolor=INK, lw=0.8))
    ax[1].axvline(0.64, color=GRAY, ls=":")
    ax[1].set(xlabel="EER, %", title="(б) Верифікація")
    ax[0].set_yticks(y, g.index, fontsize=8)
    ax[0].invert_yaxis()
    for a, col, sd in [(ax[0], g.r, g.rs), (ax[1], g.e, g.es)]:
        for yi, v, e in zip(y, col, sd):
            a.text(100 * (v + e), yi - 0.38, f"{100 * v:.1f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    save(fig, "fig14_ablation.png")


def main() -> None:
    """Будує всі рисунки звіту."""
    FIG.mkdir(parents=True, exist_ok=True)
    z = np.load(C.CACHE_DIR / f"main_seed{C.SEED}.npz")
    M = {k: z[k] for k in z.files}
    sig = dict(np.load(C.CACHE_DIR / "signal_preview.npz"))
    pp = pd.read_csv(C.RESULTS_DIR / "identification_per_patient.csv")
    fig_pipeline()
    fig_preprocessing(sig)
    fig_heartbeats(M)
    fig_mrlbp(M)
    fig_hadamard(M)
    fig_chunks(pd.read_csv(C.RESULTS_DIR / "chunk_metrics_all_seeds.csv"))
    fig_distances(M)
    fig_cmc(pd.read_csv(C.RESULTS_DIR / "identification_cmc.csv"))
    fig_per_patient(pp)
    fig_margin(pp)
    fig_confusion(pd.read_csv(C.RESULTS_DIR / "identification_confusion_10seeds.csv", index_col=0))
    stats = fig_rank1_vs_quality(pp)
    fig_best_worst(M, pp)
    fig_ablation(pd.read_csv(C.RESULTS_DIR / "ablation.csv"))
    json.dump({k: float(v) for k, v in stats.items()}, open(C.RESULTS_DIR / "identification_correlations.json", "w"),
              indent=2)
    print("Кореляції:", {k: round(float(v), 4) for k, v in stats.items()})


if __name__ == "__main__":
    main()
