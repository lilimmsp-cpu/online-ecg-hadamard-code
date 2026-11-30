"""Завантаження MIT-BIH, фільтрація, детекція R-піків (Pan-Tompkins) і сегментація."""
from __future__ import annotations

import numpy as np
import wfdb
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, find_peaks

from . import config as C


def ensure_database(data_dir=C.DATA_DIR) -> None:
    """Завантажує MIT-BIH з PhysioNet, якщо в `data_dir` ще немає всіх 48 записів."""
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [r for r in C.RECORDS if not (data_dir / f"{r}.dat").exists()]
    if missing:
        print(f"Завантажую MIT-BIH ({len(missing)} записів бракує) у {data_dir} ...")
        wfdb.dl_database("mitdb", dl_dir=str(data_dir), records=[str(r) for r in missing])


BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")


def load_record(rec: int, data_dir=C.DATA_DIR):
    """Повертає (сигнал у мВ, назва відведення, R-піки з анотацій, їхні символи).

    Анотації використовуються ЛИШЕ для контролю якості детектора та для
    додаткового (не зі статті) варіанту з фільтрацією за типом удару.
    """
    r = wfdb.rdrecord(str(data_dir / str(rec)), channels=[C.CHANNEL])
    ann = wfdb.rdann(str(data_dir / str(rec)), "atr")
    keep = [i for i, sym in enumerate(ann.symbol) if sym in BEAT_SYMBOLS]
    ref_peaks = np.asarray(ann.sample)[keep]
    ref_sym = np.asarray(ann.symbol)[keep]
    return r.p_signal[:, 0].astype(np.float64), r.sig_name[0], ref_peaks, ref_sym


def match_symbols(peaks: np.ndarray, ref_peaks: np.ndarray, ref_sym: np.ndarray,
                  fs: int = C.FS, tol_ms: int = 150) -> np.ndarray:
    """Тип удару з анотацій для кожного виявленого R-піку ('-' — хибне спрацювання)."""
    tol = int(tol_ms * fs / 1000)
    idx = np.clip(np.searchsorted(ref_peaks, peaks), 1, len(ref_peaks) - 1)
    left, right = ref_peaks[idx - 1], ref_peaks[idx]
    nearest = np.where(np.abs(peaks - left) <= np.abs(right - peaks), idx - 1, idx)
    ok = np.abs(ref_peaks[nearest] - peaks) <= tol
    return np.where(ok, ref_sym[nearest], "-")


def remove_baseline(x: np.ndarray, fs: int = C.FS) -> tuple[np.ndarray, np.ndarray]:
    """Видаляє дрейф ізолінії двома медіанними фільтрами (200 мс, потім 600 мс).

    Повертає (сигнал без дрейфу, оцінку базової лінії).
    """
    w1, w2 = (int(ms * fs / 1000) | 1 for ms in C.BASELINE_MEDIAN_MS)  # непарні вікна
    baseline = median_filter(median_filter(x, w1, mode="nearest"), w2, mode="nearest")
    return x - baseline, baseline


def lowpass(x: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """НЧ-фільтр Баттерворта (нульова фаза) для придушення м'язових шумів і мережі 60 Гц."""
    b, a = butter(C.LOWPASS_ORDER, C.LOWPASS_HZ / (fs / 2), btype="low")
    return filtfilt(b, a, x)


def preprocess(x: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """Повний ланцюжок попередньої обробки: дрейф ізолінії -> НЧ-фільтр."""
    return lowpass(remove_baseline(x, fs)[0], fs)


def pan_tompkins(x: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """Детектор QRS Pan & Tompkins (1985) з адаптивними порогами.

    Кроки: смуговий фільтр 5–15 Гц -> похідна -> квадрат -> ковзне інтегрування
    (150 мс) -> адаптивні пороги SPKI/NPKI з рефрактерним періодом 200 мс і
    пошуком пропущених ударів (search-back). Насамкінець R-пік уточнюється як
    максимум |сигналу| у вікні ±75 мс у відфільтрованому сигналі.
    """
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    bp = filtfilt(b, a, x)
    deriv = np.convolve(bp, np.array([1, 2, 0, -2, -1]) * fs / 8.0, mode="same")
    mwi = np.convolve(deriv ** 2, np.ones(int(0.15 * fs)) / int(0.15 * fs), mode="same")

    cand, _ = find_peaks(mwi, distance=int(0.2 * fs))
    init = mwi[: 2 * fs]
    spki, npki = 0.25 * init.max(), 0.5 * init.mean()
    thr = npki + 0.25 * (spki - npki)

    w = int(0.075 * fs)
    slope = lambda c: np.abs(deriv[max(c - 2 * w, 0): c + 1]).max()  # макс. нахил QRS перед піком MWI

    qrs: list[int] = []
    rr_avg = float(fs)                        # стартове припущення: 60 уд/хв
    refractory = int(0.2 * fs)
    last, last_slope = 0, None
    for p in cand:
        # search-back: інтервал без QRS > 166% середнього RR -> шукаємо пропущений удар
        # з половинним порогом; якщо пауза > 2.5 с і удару немає — знижуємо SPKI
        for _ in range(6):
            if p - last <= 1.66 * rr_avg:
                break
            gap = cand[(cand > last + int(0.36 * fs)) & (cand < p - refractory)]
            gap = gap[mwi[gap] > 0.5 * thr]
            if len(gap):
                best = int(gap[np.argmax(mwi[gap])])
                qrs.append(best)
                spki = 0.25 * mwi[best] + 0.75 * spki
                last, last_slope = best, slope(best)
            elif p - last > 2.5 * fs:
                spki *= 0.5
            else:
                break
            thr = npki + 0.25 * (spki - npki)
        is_qrs = mwi[p] > thr and (not qrs or p - qrs[-1] > refractory)
        # дискримінація T-хвилі: RR < 360 мс і нахил < 50% нахилу попереднього QRS
        if is_qrs and qrs and p - qrs[-1] < 0.36 * fs and last_slope is not None \
                and slope(p) < 0.5 * last_slope:
            is_qrs = False
        if is_qrs:
            qrs.append(int(p))
            last, last_slope = int(p), slope(p)
            spki = 0.125 * mwi[p] + 0.875 * spki
            if len(qrs) > 1:
                rr_avg = float(np.diff(qrs[-9:]).mean())
        else:
            npki = 0.125 * mwi[p] + 0.875 * npki
        thr = npki + 0.25 * (spki - npki)
    qrs.sort()

    # уточнення положення R-піку на сигналі (MWI зсунутий відносно QRS)
    half = int(0.075 * fs)
    r_peaks = []
    for q in qrs:
        lo, hi = max(q - 2 * half, 0), min(q + half, len(x))
        r_peaks.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.unique(np.array(r_peaks, dtype=int))


def detection_quality(detected: np.ndarray, reference: np.ndarray, fs: int = C.FS, tol_ms: int = 150):
    """Чутливість (Se) і позитивна передбачувальна цінність (+P) детектора відносно анотацій."""
    tol = int(tol_ms * fs / 1000)
    idx = np.searchsorted(detected, reference)
    tp = 0
    for r, i in zip(reference, idx):
        near = [detected[j] for j in (i - 1, i) if 0 <= j < len(detected)]
        tp += any(abs(d - r) <= tol for d in near)
    fp = max(len(detected) - tp, 0)
    return tp / max(len(reference), 1), tp / max(tp + fp, 1)


def segment_beats(x: np.ndarray, r_peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Нарізає серцеві цикли фіксованої довжини BEAT_LEN навколо R-піків."""
    keep = r_peaks[(r_peaks - C.BEAT_PRE >= 0) & (r_peaks + C.BEAT_POST <= len(x))]
    beats = np.stack([x[r - C.BEAT_PRE: r + C.BEAT_POST] for r in keep])
    return beats, keep
