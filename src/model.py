"""Онлайн-модель Wang et al. (ICASSP 2022): матрична факторизація + коди Адамара.

Позначення як у статті: X ∈ R^{m×n} (стовпці — зразки), V ∈ R^{n×r},
G, W ∈ R^{m×r}, H ∈ R^{n×r}. Накопичувальні матриці
C1 = Σ X Xᵀ, C2 = Σ X V, C3 = Σ Vᵀ V дозволяють оновлювати W без старих даних.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.linalg import hadamard

from . import config as C


def hadamard_codes(order: int = C.HADAMARD_ORDER) -> np.ndarray:
    """Матриця Адамара порядку `order` (конструкція Сильвестра), стовпці — коди.

    Примітка: формула (-1)^{(i-1)(j-1)} зі статті не дає ортогональної матриці;
    стандартна матриця Сильвестра має елементи (-1)^{popcount((i-1) & (j-1))}.
    """
    return hadamard(order).astype(np.float64)


class OnlineHadamardECG:
    """Інкрементне навчання проєкційної матриці W по чанках (Eq. 6–10 статті)."""

    def __init__(self, m: int, r: int = C.R_DIM, alpha=C.ALPHA, beta=C.BETA, theta=C.THETA,
                 delta=C.DELTA, n_iter: int = C.N_ITER, seed: int = C.SEED):
        self.m, self.r = m, r
        self.alpha, self.beta, self.theta, self.delta = alpha, beta, theta, delta
        self.n_iter = n_iter
        self.rng = np.random.default_rng(seed)
        self.Hmat = hadamard_codes(r)
        self.free_cols = list(self.rng.permutation(r))   # випадковий порядок призначення кодів
        self.code_of: dict[int, int] = {}                 # особа -> номер стовпця
        self.C1 = np.zeros((m, m))
        self.C2 = np.zeros((m, r))
        self.C3 = np.zeros((r, r))
        self.W = np.zeros((m, r))
        self.G = np.zeros((m, r))

    def _codes_for(self, labels: np.ndarray) -> np.ndarray:
        """Матриця H (n×r): нова особа отримує ще не використаний стовпець Адамара."""
        for y in labels:
            if y not in self.code_of:
                self.code_of[int(y)] = int(self.free_cols.pop(0))
        return np.stack([self.Hmat[:, self.code_of[int(y)]] for y in labels])

    def partial_fit(self, X_new: np.ndarray, y_new: np.ndarray) -> float:
        """Один раунд онлайн-навчання на новому чанку.

        X_new: (n_t, m) — зразки рядками; повертає час навчання в секундах.
        """
        t0 = time.perf_counter()
        a, b, th, d = self.alpha, self.beta, self.theta, self.delta
        X = X_new.T                                   # m × n_t
        H = self._codes_for(y_new)                    # n_t × r
        V = H.copy()                                  # ініціалізація V⃗ кодами
        C1 = self.C1 + X @ X.T                        # Eq. 7
        A_inv = np.linalg.inv(C1 + (d / a) * np.eye(self.m))
        I_r = np.eye(self.r)
        for _ in range(self.n_iter):
            C2 = self.C2 + X @ V                      # C2(t) = C2(t-1) + X⃗ V⃗
            C3 = self.C3 + V.T @ V                    # C3(t) = C3(t-1) + V⃗ᵀ V⃗
            W = A_inv @ C2                            # Eq. 6
            G = C2 @ np.linalg.inv(C3 + (d / b) * I_r)  # Eq. 8
            V = (a * X.T @ W + b * X.T @ G + th * H) @ np.linalg.inv((a + th) * I_r + b * G.T @ G)  # Eq. 10
        # фіксуємо стан раунду з остаточним V⃗
        self.C1 = C1
        self.C2 = self.C2 + X @ V
        self.C3 = self.C3 + V.T @ V
        self.W = A_inv @ self.C2
        self.G = self.C2 @ np.linalg.inv(self.C3 + (d / b) * I_r)
        return time.perf_counter() - t0

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Латентне представлення Xᵀ W для зразків рядками (n, m) -> (n, r)."""
        return X @ self.W


def pairwise_dist(Q: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Евклідові відстані між рядками Q (запити) та E (еталони)."""
    sq = (Q ** 2).sum(1)[:, None] + (E ** 2).sum(1)[None, :] - 2 * Q @ E.T
    return np.sqrt(np.maximum(sq, 0))


def verification_curves(D: np.ndarray, q_lab: np.ndarray, e_lab: np.ndarray):
    """FAR/FRR для всіх порогів за матрицею відстаней D (запити × еталони).

    Прийняття, якщо відстань ≤ порогу. Повертає dict з genuine/impostor,
    порогами, FAR, FRR, EER і порогом EER.
    """
    same = q_lab[:, None] == e_lab[None, :]
    gen, imp = D[same], D[~same]
    thr = np.unique(np.concatenate([gen, imp, [0.0, D.max() + 1e-9]]))
    gen_s, imp_s = np.sort(gen), np.sort(imp)
    far = np.searchsorted(imp_s, thr, side="right") / len(imp_s)
    frr = 1 - np.searchsorted(gen_s, thr, side="right") / len(gen_s)
    i = int(np.argmin(np.abs(far - frr)))
    # лінійна інтерполяція точки перетину FAR = FRR між сусідніми порогами
    j = i + 1 if i + 1 < len(thr) and (far[i] - frr[i]) * (far[i + 1] - frr[i + 1]) <= 0 else max(i - 1, 0)
    df = (far[j] - frr[j]) - (far[i] - frr[i])
    w = 0.0 if df == 0 else -(far[i] - frr[i]) / df
    eer = float(far[i] + w * (far[j] - far[i]))
    eer_thr = float(thr[i] + w * (thr[j] - thr[i]))
    return dict(genuine=gen, impostor=imp, thr=thr, far=far, frr=frr, eer=eer, eer_thr=eer_thr)
