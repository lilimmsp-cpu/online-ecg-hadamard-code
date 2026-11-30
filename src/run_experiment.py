"""Повний експеримент: MIT-BIH -> сегментація -> 1DMRLBP -> онлайн-навчання по чанках.

Запуск із кореня проєкту:
    venv\\Scripts\\python -m src.run_experiment

Результати й кеш для дашборду записуються в `cache/` і `results/`.
"""
from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
import wfdb

from . import config as C
from .features import mrlbp_batch
from .model import OnlineHadamardECG, pairwise_dist, verification_curves
from .preprocessing import (detection_quality, ensure_database, load_record, match_symbols,
                            pan_tompkins, preprocess, remove_baseline, segment_beats)


# ---------------------------------------------------------------- 1. сигнали та цикли
def build_beat_cache() -> dict:
    """Обробляє всі 48 записів; кешує цикли, R-піки, якість детекції та прев'ю сигналів."""
    path = C.CACHE_DIR / "beats_all.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    ensure_database()
    beats, subj, rec_of_beat, syms, quality, preview = [], [], [], [], [], {}
    for rec in C.RECORDS:
        raw, lead, ref, ref_sym = load_record(rec)
        filt = preprocess(raw)
        peaks = pan_tompkins(filt)
        se, ppv = detection_quality(peaks, ref)
        b, kept = segment_beats(filt, peaks)
        beats.append(b.astype(np.float32))
        syms.append(match_symbols(kept, ref, ref_sym))
        sid = C.SAME_SUBJECT.get(rec, rec)
        subj.append(np.full(len(b), sid))
        rec_of_beat.append(np.full(len(b), rec))
        quality.append((rec, sid, lead, len(ref), len(peaks), se, ppv))
        n = 10 * C.FS                                          # 10-секундне прев'ю
        _, base = remove_baseline(raw[:n])
        preview[rec] = np.stack([raw[:n], base, filt[:n]]).astype(np.float32)
        print(f"  запис {rec}: {lead}, ударів (анот.) {len(ref)}, детекція {len(peaks)}, "
              f"Se={se:.4f}, +P={ppv:.4f}")
    q = pd.DataFrame(quality, columns=["record", "subject", "lead", "n_ref", "n_detected", "Se", "PPV"])
    q.to_csv(C.RESULTS_DIR / "rpeak_detection_quality.csv", index=False)
    data = dict(beats=np.concatenate(beats), subject=np.concatenate(subj),
                record=np.concatenate(rec_of_beat), symbol=np.concatenate(syms))
    np.savez_compressed(path, **data)
    np.savez_compressed(C.CACHE_DIR / "signal_preview.npz",
                        **{str(k): v for k, v in preview.items()})
    return data


# ---------------------------------------------------------------- 2. протокол
def sample_protocol(subject: np.ndarray, symbol: np.ndarray, seed: int, mode: str = C.PROTOCOL):
    """Для кожної з 47 осіб випадково бере 12 циклів: 7 у train, 5 у test.

    mode="dominant": лише цикли найчастішого для особи типу удару (гомогенні);
    mode="random": будь-які виявлені цикли.
    """
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for s in np.unique(subject):
        pool = np.flatnonzero(subject == s)
        if mode == "dominant":
            types, counts = np.unique(symbol[pool], return_counts=True)
            pool = pool[symbol[pool] == types[np.argmax(counts)]]
        idx = rng.choice(pool, C.SAMPLES_PER_SUBJECT, replace=False)
        te.extend(idx[: C.N_TEST])
        tr.extend(idx[C.N_TEST:])
    tr = rng.permutation(np.array(tr))                     # потік даних у випадковому порядку
    return tr, np.array(te)


def gallery(beats, labels):
    """Еталон кожної особи — середній («гомологічний») цикл її навчальних циклів."""
    ids = np.unique(labels)
    return ids, np.stack([beats[labels == s].mean(0) for s in ids])


def evaluate(model, Fq, yq, Fe, ye):
    """Rank-1, FAR/FRR/EER і матриця відстаней для даної моделі."""
    D = pairwise_dist(model.transform(Fq), model.transform(Fe))
    pred = ye[np.argmin(D, 1)]
    acc = float((pred == yq).mean())
    vc = verification_curves(D, yq, ye)
    return acc, vc, D, pred


def run_seed(data: dict, seed: int, keep_details: bool = False, mode: str = C.PROTOCOL,
             featfn=mrlbp_batch) -> dict:
    """Один повний прогін онлайн-навчання (5 чанків) для заданого seed."""
    beats, subject = data["beats"], data["subject"]
    tr, te = sample_protocol(subject, data["symbol"], seed, mode)
    Xtr_b, ytr = beats[tr].astype(np.float64), subject[tr]
    Xte_b, yte = beats[te].astype(np.float64), subject[te]
    Ftr, Fte = featfn(Xtr_b), featfn(Xte_b)

    model = OnlineHadamardECG(m=Ftr.shape[1], seed=seed)
    bounds = np.cumsum((0,) + C.CHUNK_SIZES)
    rows, details = [], {"W": [], "D": [], "pred": []}
    # еталони за всією навчальною вибіркою (режим статті) — фіксовані для всіх раундів
    e_ids, e_beats = gallery(Xtr_b, ytr)
    Fe = featfn(e_beats)
    for t in range(len(C.CHUNK_SIZES)):
        sl = slice(bounds[t], bounds[t + 1])
        sec = model.partial_fit(Ftr[sl], ytr[sl])
        acc, vc, D, pred = evaluate(model, Fte, yte, Fe, e_ids)
        # альтернативний «чесно онлайн» режим: еталони лише з уже побачених даних
        seen = slice(0, bounds[t + 1])
        s_ids, s_beats = gallery(Xtr_b[seen], ytr[seen])
        acc_seen, vc_seen, _, _ = evaluate(model, Fte, yte, featfn(s_beats), s_ids)
        far_eer = float(np.interp(vc["eer_thr"], vc["thr"], vc["far"]))
        frr_eer = float(np.interp(vc["eer_thr"], vc["thr"], vc["frr"]))
        rows.append(dict(seed=seed, chunk=t + 1, n_chunk=sl.stop - sl.start, n_seen=int(bounds[t + 1]),
                         n_subjects_seen=len(model.code_of), rank1=acc, eer=vc["eer"],
                         far_at_eer=far_eer, frr_at_eer=frr_eer, train_time_s=sec,
                         rank1_seen_gallery=acc_seen, eer_seen_gallery=vc_seen["eer"]))
        if keep_details:
            details["W"].append(model.W.astype(np.float32))
            details["D"].append(D.astype(np.float32))
            details["pred"].append(pred)

    # batch-еталон: усі навчальні дані одним чанком (для порівняння онлайн vs batch)
    batch = OnlineHadamardECG(m=Ftr.shape[1], seed=seed)
    t_batch = batch.partial_fit(Ftr, ytr)
    acc_b, vc_b, _, _ = evaluate(batch, Fte, yte, Fe, e_ids)
    out = dict(rows=rows, batch=dict(seed=seed, rank1=acc_b, eer=vc_b["eer"], train_time_s=t_batch))
    if keep_details:
        out.update(details=details, tr=tr, te=te, Ftr=Ftr, Fte=Fte, Fe=Fe, e_ids=e_ids, ytr=ytr,
                   yte=yte, model=model, vc=vc)
    return out


# ---------------------------------------------------------------- 3. головна функція
def main() -> None:
    """Запускає експеримент для всіх seed і зберігає кеш та результати."""
    C.CACHE_DIR.mkdir(exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    print("1) Попередня обробка та сегментація MIT-BIH ...")
    data = build_beat_cache()
    print(f"   циклів: {len(data['beats'])}, осіб: {len(np.unique(data['subject']))}")

    print("2) Онлайн-навчання по чанках для seed:", C.SEEDS)
    all_rows, batch_rows, main = [], [], None
    for s in C.SEEDS:
        res = run_seed(data, s, keep_details=(s == C.SEED))
        all_rows += res["rows"]
        batch_rows.append(res["batch"])
        if s == C.SEED:
            main = res
        last = res["rows"][-1]
        print(f"   seed {s}: Rank-1 = {last['rank1']:.4f}, EER = {last['eer']:.4f}, "
              f"batch Rank-1 = {res['batch']['rank1']:.4f}")
    if main is None:                      # основний seed не входить у SEEDS
        main = run_seed(data, C.SEED, keep_details=True)

    print("3) Абляції (ті самі 10 seed, фінальний чанк) ...")
    variants = [
        ("Основний: гомогенні цикли + 1DMRLBP", C.PROTOCOL, mrlbp_batch),
        ("Будь-які цикли (вкл. аритмічні) + 1DMRLBP", "random", mrlbp_batch),
        ("Гомогенні цикли + сирий цикл 260 точок (без 1DMRLBP)", "dominant", lambda B: B),
        ("Будь-які цикли + сирий цикл 260 точок (без 1DMRLBP)", "random", lambda B: B),
    ]
    abl = []
    for name, mode, fn in variants:
        for s in C.SEEDS:
            r = all_rows[C.SEEDS.index(s) * len(C.CHUNK_SIZES) + len(C.CHUNK_SIZES) - 1] if name.startswith("Основний") \
                else run_seed(data, s, mode=mode, featfn=fn)["rows"][-1]
            abl.append(dict(variant=name, seed=s, rank1=r["rank1"], eer=r["eer"]))
        a = pd.DataFrame(abl)
        a = a[a.variant == name]
        print(f"   {name}: Rank-1 = {a.rank1.mean():.4f}, EER = {a.eer.mean():.4f}")
    pd.DataFrame(abl).to_csv(C.RESULTS_DIR / "ablation.csv", index=False)

    df = pd.DataFrame(all_rows)
    df.to_csv(C.RESULTS_DIR / "chunk_metrics_all_seeds.csv", index=False)
    pd.DataFrame(batch_rows).to_csv(C.RESULTS_DIR / "batch_baseline_all_seeds.csv", index=False)

    # зведення: середнє ± 95% ДІ (t-розподіл) по seed для фінального раунду
    from scipy import stats
    fin = df[df.chunk == len(C.CHUNK_SIZES)]
    summ = {}
    for col in ["rank1", "eer", "far_at_eer", "frr_at_eer", "train_time_s", "rank1_seen_gallery"]:
        v = fin[col].to_numpy()
        h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        summ[col] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), ci95=[float(v.mean() - h), float(v.mean() + h)],
                         min=float(v.min()), max=float(v.max()))
    summ["chunk_time_mean_all_rounds_s"] = float(df.train_time_s.mean())
    summ["n_seeds"] = len(C.SEEDS)
    summ["n_test_per_seed"] = int(47 * C.N_TEST)
    summ["main_seed"] = {k: v for k, v in main["rows"][-1].items()}

    # кеш детальних результатів основного seed для дашборду
    d = main["details"]
    vc = main["vc"]
    np.savez_compressed(
        C.CACHE_DIR / f"main_seed{C.SEED}.npz",
        W=np.stack(d["W"]), D=np.stack(d["D"]), pred=np.stack(d["pred"]),
        tr=main["tr"], te=main["te"], ytr=main["ytr"], yte=main["yte"],
        Ftr=main["Ftr"].astype(np.float32), Fte=main["Fte"].astype(np.float32),
        Fe=main["Fe"].astype(np.float32), e_ids=main["e_ids"],
        code_subjects=np.array(list(main["model"].code_of.keys())),
        code_cols=np.array(list(main["model"].code_of.values())),
        thr=vc["thr"], far=vc["far"], frr=vc["frr"], genuine=vc["genuine"], impostor=vc["impostor"],
        eer=vc["eer"], eer_thr=vc["eer_thr"],
        beats_tr=data["beats"][main["tr"]], beats_te=data["beats"][main["te"]],
    )
    # невелика вибірка циклів кожного запису для вкладки «Сигнал»
    rng = np.random.default_rng(C.SEED)
    sample = {}
    for rec in C.RECORDS:
        idx = np.flatnonzero(data["record"] == rec)
        sample[str(rec)] = data["beats"][np.sort(rng.choice(idx, min(40, len(idx)), replace=False))]
    np.savez_compressed(C.CACHE_DIR / "beats_preview.npz", **sample)

    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               pandas=pd.__version__, wfdb=wfdb.__version__, platform=platform.platform())
    cfg = {k: getattr(C, k) for k in dir(C) if k.isupper() and not k.endswith("_DIR") and k != "ROOT"}
    json.dump(dict(summary=summ, config=cfg, environment=env, runtime_s=time.time() - t0),
              open(C.RESULTS_DIR / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(summ, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"Готово за {time.time() - t0:.1f} с")


if __name__ == "__main__":
    main()
