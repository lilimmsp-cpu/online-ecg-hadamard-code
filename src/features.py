"""Дескриптор 1DMRLBP (One-Dimensional Multi-Resolution Local Binary Patterns).

Реконструкція за Louis & Hatzinakos (2016): для кожної точки сигналу x[c]
беремо p сусідів (p/2 ліворуч і p/2 праворуч) на відстані d, d·2, ...,
кодуємо знак різниці s(x[c+k·d] - x[c]) у p-бітне число й будуємо гістограму
кодів. Мультироздільність — кілька відстаней d; часова інформація —
гістограми в кількох послідовних вікнах серцевого циклу. Усі гістограми
нормуються (сума = 1) і конкатенуються.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def lbp_codes(beat: np.ndarray, p: int, d: int) -> np.ndarray:
    """Повертає 1D LBP-коди для всіх точок, де всі сусіди в межах сигналу."""
    half = p // 2
    offsets = [k * d for k in range(-half, 0)] + [k * d for k in range(1, half + 1)]
    reach = half * d
    centre = beat[reach: len(beat) - reach]
    codes = np.zeros(centre.shape, dtype=np.int64)
    for bit, off in enumerate(offsets):
        neigh = beat[reach + off: len(beat) - reach + off]
        codes |= (neigh >= centre).astype(np.int64) << bit
    return codes


def mrlbp(beat: np.ndarray, p: int = C.LBP_P, ds=C.LBP_D, n_win: int = C.LBP_WINDOWS) -> np.ndarray:
    """Вектор ознак 1DMRLBP одного серцевого циклу (довжина 2^p · len(ds) · n_win)."""
    n_bins = 2 ** p
    feats = []
    for d in ds:
        codes = lbp_codes(beat, p, d)
        for w in np.array_split(codes, n_win):
            h = np.bincount(w, minlength=n_bins).astype(np.float64)
            feats.append(h / max(h.sum(), 1.0))
    return np.concatenate(feats)


def mrlbp_batch(beats: np.ndarray) -> np.ndarray:
    """1DMRLBP для масиву циклів (n, 260) -> (n, m)."""
    return np.stack([mrlbp(b) for b in beats])


def feature_names(p: int = C.LBP_P, ds=C.LBP_D, n_win: int = C.LBP_WINDOWS) -> list[str]:
    """Підписи ознак: d, номер вікна, LBP-код."""
    return [f"d={d}|w{w + 1}|code{c}" for d in ds for w in range(n_win) for c in range(2 ** p)]
