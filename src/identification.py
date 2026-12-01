"""Ідентифікація 47 пацієнтів MIT-BIH: детальний аналіз по кожному пацієнту.

Для кожного з 10 seed модель навчається онлайн по 5 чанках, після чого кожен
тестовий цикл (5 на пацієнта) порівнюється з еталонами всіх 47 осіб.
Разом на пацієнта: 10 seed × 5 = 50 запитів.

Запуск: venv\\Scripts\\python -m src.identification
Результати: results/identification_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .model import verification_curves
from .run_experiment import build_beat_cache, run_seed

BEAT_TYPES = {"N": "норма", "L": "блокада ЛНПГ", "R": "блокада ПНПГ", "/": "стимульований",
              "V": "шлуночкова ЕС", "A": "передсердна ЕС", "f": "зливний стимульований"}


def subj_name(s) -> str:
    """Підпис пацієнта: номер запису MIT-BIH (201 і 202 — одна людина)."""
    return "201+202" if int(s) == 201 else str(int(s))


def patient_meta(data: dict) -> pd.DataFrame:
    """Відведення, домінантний тип удару, кількість циклів і якість детекції для кожного пацієнта."""
    q = pd.read_csv(C.RESULTS_DIR / "rpeak_detection_quality.csv")
    rows = []
    for s in np.unique(data["subject"]):
        m = data["subject"] == s
        types, counts = np.unique(data["symbol"][m], return_counts=True)
        dom = types[np.argmax(counts)]
        qs = q[q.subject == s]
        rows.append(dict(subject=int(s), patient=subj_name(s), lead="/".join(sorted(set(qs.lead))),
                         n_beats=int(m.sum()), dominant_type=dom,
                         dominant_type_ua=BEAT_TYPES.get(dom, dom),
                         dominant_share=float(counts.max() / m.sum()),
                         rpeak_Se=float((qs.Se * qs.n_ref).sum() / qs.n_ref.sum()),
                         rpeak_PPV=float(qs.PPV.mean())))
    return pd.DataFrame(rows)


def main() -> None:
    """Запускає 10 seed, збирає запити, рахує CMC, таблицю по пацієнтах і матрицю плутанини."""
    data = build_beat_cache()
    per_query, cmc_rows, conf = [], [], None
    for seed in C.SEEDS:
        res = run_seed(data, seed, keep_details=True)
        D = res["details"]["D"][-1].astype(np.float64)        # 235 × 47 після останнього чанку
        yte, e_ids = res["yte"], res["e_ids"]
        own = np.searchsorted(e_ids, yte)
        d_own = D[np.arange(len(yte)), own]
        rank = (D < d_own[:, None]).sum(1) + 1                # ранг власного еталона
        Dm = D.copy()
        Dm[np.arange(len(yte)), own] = np.inf
        imp_idx = Dm.argmin(1)
        pred = e_ids[D.argmin(1)]
        for j in range(len(yte)):
            per_query.append(dict(seed=seed, subject=int(yte[j]), pred=int(pred[j]), rank=int(rank[j]),
                                  d_own=float(d_own[j]), nearest_impostor=int(e_ids[imp_idx[j]]),
                                  d_nearest_impostor=float(Dm[j, imp_idx[j]])))
        cmc = [(rank <= k).mean() for k in range(1, len(e_ids) + 1)]
        cmc_rows += [dict(seed=seed, k=k + 1, rate=v) for k, v in enumerate(cmc)]
        cm = pd.crosstab(pd.Categorical(yte, e_ids), pd.Categorical(pred, e_ids), dropna=False).to_numpy()
        conf = cm if conf is None else conf + cm
        print(f"seed {seed}: Rank-1 {cmc[0]:.4f}, Rank-5 {cmc[4]:.4f}")

    q = pd.DataFrame(per_query)
    q.to_csv(C.RESULTS_DIR / "identification_per_query.csv", index=False)
    cmc = pd.DataFrame(cmc_rows)
    cmc.to_csv(C.RESULTS_DIR / "identification_cmc.csv", index=False)

    # ---------------- таблиця по пацієнтах
    meta = patient_meta(data)
    rows = []
    for s, g in q.groupby("subject"):
        wrong = g[g.pred != s]
        top_conf = wrong.pred.value_counts()
        # користувацький EER: 50 genuine-відстаней цього пацієнта проти його impostor-відстаней
        # (наближення: найближчий чужий еталон для кожного запиту)
        D_lab = np.r_[g.d_own, g.d_nearest_impostor]
        vc = verification_curves(D_lab[:, None], np.r_[np.zeros(len(g)), np.ones(len(g))],
                                 np.array([0]))
        per_seed = g.groupby("seed").apply(lambda x: (x["rank"] == 1).mean(), include_groups=False)
        rows.append(dict(subject=s, n_queries=len(g), rank1=(g["rank"] == 1).mean(),
                         rank1_sd_seeds=per_seed.std(ddof=1), rank5=(g["rank"] <= 5).mean(),
                         mean_rank=g["rank"].mean(), d_own=g.d_own.mean(),
                         d_nearest_impostor=g.d_nearest_impostor.mean(),
                         margin=(g.d_nearest_impostor - g.d_own).mean(),
                         eer_vs_nearest=vc["eer"],
                         most_confused_with=subj_name(top_conf.index[0]) if len(top_conf) else "—",
                         n_confused=int(top_conf.iloc[0]) if len(top_conf) else 0))
    pp = meta.merge(pd.DataFrame(rows), on="subject").sort_values("rank1", ascending=False)
    pp.to_csv(C.RESULTS_DIR / "identification_per_patient.csv", index=False)

    # ---------------- матриця плутанини (сума по 10 seed) і найчастіші пари
    e_ids = np.unique(q.subject)
    pd.DataFrame(conf, index=[subj_name(s) for s in e_ids],
                 columns=[subj_name(s) for s in e_ids]).to_csv(C.RESULTS_DIR / "identification_confusion_10seeds.csv")
    pairs = (q[q.pred != q.subject].assign(pair=lambda d: d.subject.map(subj_name) + " → " + d.pred.map(subj_name))
             .pair.value_counts().head(15).rename_axis("pair").reset_index(name="count"))
    pairs.to_csv(C.RESULTS_DIR / "identification_top_confusions.csv", index=False)

    # ---------------- зведення за типом удару
    by_type = (pp.groupby("dominant_type_ua").agg(n_patients=("subject", "size"), rank1=("rank1", "mean"),
                                                 margin=("margin", "mean")).sort_values("rank1"))
    by_type.to_csv(C.RESULTS_DIR / "identification_by_beat_type.csv")

    agg = cmc.groupby("k").rate.agg(["mean", "std"])
    print(f"\nCMC: Rank-1 {agg.loc[1, 'mean']:.4f}±{agg.loc[1, 'std']:.4f}, Rank-5 {agg.loc[5, 'mean']:.4f}, "
          f"Rank-10 {agg.loc[10, 'mean']:.4f}")
    print(f"Пацієнтів зі 100% Rank-1: {(pp.rank1 == 1).sum()}, нижче 50%: {(pp.rank1 < 0.5).sum()}")
    print(by_type.round(3).to_string())
    print(pairs.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
