"""Науковий дашборд: відтворення Wang et al., «Online ECG Biometrics via Hadamard Code» (ICASSP 2022).

Запуск:  venv\\Scripts\\streamlit run dashboard.py
Усі дані беруться з кешу (`cache/`, `results/`), створеного `python -m src.run_experiment`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

from src import config as C
from src.features import lbp_codes, mrlbp
from src.model import hadamard_codes, pairwise_dist, verification_curves

st.set_page_config(page_title="Online ECG Biometrics · Hadamard", page_icon="❤️", layout="wide")

# Палітра (валідована категоріальна + послідовна синя + дивергентна синя↔червона)
BLUE, ORANGE, AQUA, GRAY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#e34948"
SEQ_BLUE = [[0, "#f0efec"], [0.25, "#9ec5f4"], [0.5, "#3987e5"], [0.75, "#1c5cab"], [1, "#0d366b"]]
SEQ_BLUE_R = [[1 - p, c] for p, c in SEQ_BLUE][::-1]   # темніше = менша відстань
DIVERGING =[[0, RED], [0.5, "#f0efec"], [1, BLUE]]
PAPER = dict(rank1=0.9915, eer=0.0064)  # Таблиця 1 статті (MIT-BIH, «OURS»)


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    """Єдиний стриманий стиль графіків: тонка сітка, легенда зверху, hover по осі."""
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=70, b=10), template="plotly_white",
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0), font=dict(size=13),
                      title=dict(y=0.98, yanchor="top"))
    fig.update_xaxes(gridcolor="#ecebe8", zeroline=False)
    fig.update_yaxes(gridcolor="#ecebe8", zeroline=False)
    return fig


# ----------------------------------------------------------------------------- дані
@st.cache_data
def load_summary():
    """Зведені метрики, конфігурація та середовище."""
    return json.load(open(C.RESULTS_DIR / "summary.json", encoding="utf-8"))


@st.cache_data
def load_tables():
    """Метрики по чанках для всіх seed, batch-еталон і якість детекції R-піків."""
    return (pd.read_csv(C.RESULTS_DIR / "chunk_metrics_all_seeds.csv"),
            pd.read_csv(C.RESULTS_DIR / "batch_baseline_all_seeds.csv"),
            pd.read_csv(C.RESULTS_DIR / "rpeak_detection_quality.csv"))


@st.cache_data
def load_main():
    """Детальні результати основного seed (W, відстані, ROC, ознаки)."""
    z = np.load(C.CACHE_DIR / f"main_seed{C.SEED}.npz")
    return {k: z[k] for k in z.files}


@st.cache_data
def load_previews():
    """10-секундні прев'ю сигналів (сирий, базова лінія, відфільтрований) і вибірки циклів."""
    s = np.load(C.CACHE_DIR / "signal_preview.npz")
    b = np.load(C.CACHE_DIR / "beats_preview.npz")
    return {k: s[k] for k in s.files}, {k: b[k] for k in b.files}


summary = load_summary()
S = summary["summary"]
chunks, batch, rq = load_tables()
M = load_main()
sig_prev, beat_prev = load_previews()
n_seeds = S["n_seeds"]

st.title("Онлайн ECG-біометрія на кодах Адамара — відтворення")
st.caption("Wang K., Yang G., Huang Y., Yang L., Yin Y. *Online ECG Biometrics via Hadamard Code.* "
           "ICASSP 2022, pp. 2924–2928. DOI: 10.1109/ICASSP43922.2022.9747753 · База: MIT-BIH Arrhythmia (47 осіб)")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Огляд і метрики", "🫀 Сигнал ЕКГ та 1DMRLBP",
                                        "🧮 Коди Адамара та чанки", "📏 Евклідові відстані",
                                        "🧑‍🤝‍🧑 Ідентифікація 47 пацієнтів"])

# ============================================================================ Вкладка 1
with tab1:
    r1, eer = S["rank1"], S["eer"]
    c = st.columns(5)
    c[0].metric("Rank-1 точність", f"{100 * r1['mean']:.2f}%",
                f"{100 * (r1['mean'] - PAPER['rank1']):+.2f} п.п. до статті", delta_color="normal")
    c[1].metric("EER", f"{100 * eer['mean']:.2f}%",
                f"{100 * (eer['mean'] - PAPER['eer']):+.2f} п.п. до статті", delta_color="inverse")
    c[2].metric("Суб'єктів", "47", help="48 записів; 201 і 202 — одна особа")
    c[3].metric("Матриця Адамара", f"{C.HADAMARD_ORDER}×{C.HADAMARD_ORDER}", help=f"Порядок 2^7, r = {C.R_DIM}")
    c[4].metric("Час навчання чанку", f"{1000 * S['chunk_time_mean_all_rounds_s']:.1f} мс",
                help=f"Середнє по всіх чанках і seed; m = {M['Ftr'].shape[1]} ознак 1DMRLBP")
    st.caption(f"Значення — середнє по {n_seeds} випадкових розбиттях (seed 0…{n_seeds - 1}), "
               f"фінальний (5-й) чанк; на кожне розбиття {S['n_test_per_seed']} тестових циклів.")

    st.subheader("Стаття vs наш експеримент")

    def ci(d, k=100):
        return f"{k * d['mean']:.2f} (95% ДІ {k * d['ci95'][0]:.2f}–{k * d['ci95'][1]:.2f})"

    comp = pd.DataFrame([
        ["Rank-1 точність, %", "99.15", ci(r1), "не відтворено"],
        ["EER, %", "0.64", ci(eer), "не відтворено"],
        ["FAR при порозі EER, %", "—", ci(S["far_at_eer"]), "FAR = FRR у точці EER за визначенням"],
        ["FRR при порозі EER, %", "—", ci(S["frr_at_eer"]), "у статті не наведено"],
        ["Rank-1, еталони лише з побачених даних, %", "—", ci(S["rank1_seen_gallery"]), "додатковий режим"],
        ["Batch-навчання (усі дані одним чанком), Rank-1 %", "—",
         f"{100 * batch.rank1.mean():.2f} ± {100 * batch.rank1.std():.2f}", "онлайн ≈ batch?"],
        ["Час навчання одного чанку, мс", "—", f"{1000 * S['chunk_time_mean_all_rounds_s']:.2f}", "CPU, numpy"],
        ["Суб'єкти / тест на особу / чанки", "47 / 5 / 70+70+70+70+49", "47 / 5 / 70+70+70+70+49", "точно"],
        ["Довжина циклу / r / порядок Адамара / ітерацій", "260 / 128 / 2⁷ / 6", "260 / 128 / 2⁷ / 6", "точно"],
        ["α, β, θ, δ", "1, 1, 1, 1", "1, 1, 1, 1", "точно"],
    ], columns=["Показник", "Стаття (Табл. 1)", "Наш експеримент", "Коментар"])
    st.dataframe(comp, hide_index=True, width="stretch")

    st.subheader("Абляції: що найбільше впливає на розрив зі статтею")
    abl = pd.read_csv(C.RESULTS_DIR / "ablation.csv")
    ag = abl.groupby("variant", sort=False).agg(r=("rank1", "mean"), rs=("rank1", "std"),
                                                e=("eer", "mean")).reset_index()
    fig = go.Figure(go.Bar(y=ag.variant, x=100 * ag.r, orientation="h", marker_color=BLUE,
                           error_x=dict(type="data", array=100 * ag.rs, color=GRAY, thickness=1.2),
                           text=[f"{100 * v:.1f}%  (EER {100 * e:.1f}%)" for v, e in zip(ag.r, ag.e)],
                           textposition="inside", insidetextanchor="end", textfont=dict(color="white"),
                           hovertemplate="%{y}<br>Rank-1 = %{x:.2f}%<extra></extra>"))
    fig.add_vline(x=100 * PAPER["rank1"], line_dash="dot", line_color=GRAY,
                  annotation_text="Стаття 99.15%", annotation_position="top")
    fig.update_layout(xaxis_title=f"Rank-1, % (середнє ± SD, {n_seeds} seed)", xaxis_range=[0, 100],
                      yaxis_autorange="reversed")
    st.plotly_chart(style(fig, 300), width="stretch")

    st.subheader("Результати по кожному seed (фінальний чанк)")
    fin = chunks[chunks.chunk == chunks.chunk.max()].copy()
    show = fin[["seed", "rank1", "eer", "far_at_eer", "frr_at_eer", "rank1_seen_gallery", "train_time_s"]].copy()
    for col in ["rank1", "eer", "far_at_eer", "frr_at_eer", "rank1_seen_gallery"]:
        show[col] = (100 * show[col]).round(2)
    show["train_time_s"] = (1000 * show["train_time_s"]).round(2)
    show.columns = ["seed", "Rank-1, %", "EER, %", "FAR, %", "FRR, %", "Rank-1 (побачені), %", "Час чанку, мс"]
    st.dataframe(show, hide_index=True, width="stretch")

    with st.expander("Якість детекції R-піків (Pan-Tompkins vs анотації MIT-BIH, допуск 150 мс)"):
        st.write(f"Середня чутливість Se = **{100 * rq.Se.mean():.2f}%**, "
                 f"+P = **{100 * rq.PPV.mean():.2f}%** по 48 записах.")
        st.dataframe(rq.round(4), hide_index=True, width="stretch")
    with st.expander("Параметри та середовище (для відтворюваності)"):
        st.json({"config": summary["config"], "environment": summary["environment"]})

# ============================================================================ Вкладка 2
with tab2:
    recs = [str(r) for r in C.RECORDS]
    rec = st.selectbox("Запис MIT-BIH", recs, index=0, help="201 і 202 — одна особа")
    raw, base, filt = sig_prev[rec]
    t = np.arange(len(raw)) / C.FS

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Сирий сигнал і оцінка дрейфу ізолінії",
                                        "Після видалення дрейфу (медіанні 200/600 мс) і НЧ 40 Гц"))
    fig.add_trace(go.Scatter(x=t, y=raw, name="Сирий сигнал", line=dict(color=GRAY, width=1.2)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=base, name="Базова лінія", line=dict(color=ORANGE, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=filt, name="Відфільтрований", line=dict(color=BLUE, width=1.4)), 2, 1)
    fig.update_xaxes(title_text="Час, с", row=2, col=1)
    fig.update_yaxes(title_text="мВ", row=1, col=1)
    fig.update_yaxes(title_text="мВ", row=2, col=1)
    fig.update_layout(hovermode="x unified")
    style(fig, 560).update_layout(legend=dict(y=-0.12, yanchor="top"), margin=dict(b=60))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    beats = beat_prev[rec]
    tb = (np.arange(C.BEAT_LEN) - C.BEAT_PRE) / C.FS * 1000
    with left:
        fig = go.Figure()
        for i, b in enumerate(beats):
            fig.add_trace(go.Scatter(x=tb, y=b, mode="lines", line=dict(color=BLUE, width=1), opacity=0.25,
                                     showlegend=i == 0, name="Окремі цикли", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=tb, y=beats.mean(0), name="Середній цикл", line=dict(color=ORANGE, width=2.5)))
        fig.add_vline(x=0, line_dash="dot", line_color=GRAY, annotation_text="R")
        fig.update_layout(title=f"{len(beats)} серцевих циклів по {C.BEAT_LEN} точок",
                          xaxis_title="Час від R-піку, мс", yaxis_title="мВ")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        k = st.slider("Номер циклу", 0, len(beats) - 1, 0)
        d = st.selectbox("Роздільність d (відстань між сусідами)", list(C.LBP_D))
        codes = lbp_codes(beats[k].astype(float), C.LBP_P, d)
        fig = go.Figure(go.Histogram(x=codes, xbins=dict(start=-0.5, end=2 ** C.LBP_P - 0.5, size=1),
                                     marker_color=BLUE, marker_line=dict(color="white", width=1)))
        fig.update_layout(title=f"Гістограма 1D-LBP кодів (p = {C.LBP_P}, d = {d}), увесь цикл",
                          xaxis_title=f"LBP-код (0…{2 ** C.LBP_P - 1})", yaxis_title="Кількість точок",
                          bargap=0)
        st.plotly_chart(style(fig), width="stretch")

    vec = mrlbp(beats[k].astype(float))
    fig = go.Figure(go.Scatter(y=vec, mode="lines", line=dict(color=BLUE, width=1.2), name="1DMRLBP"))
    block = 2 ** C.LBP_P
    for j in range(1, len(C.LBP_D) * C.LBP_WINDOWS):
        fig.add_vline(x=j * block - 0.5, line_color="#d6d5d0", line_width=1,
                      line_dash="solid" if j % C.LBP_WINDOWS == 0 else "dot")
    for i, dd in enumerate(C.LBP_D):
        fig.add_annotation(x=(i + 0.5) * C.LBP_WINDOWS * block, y=vec.max() * 1.05, text=f"d = {dd}",
                           showarrow=False)
    fig.update_layout(title=f"Повний вектор ознак 1DMRLBP (m = {len(vec)}: {len(C.LBP_D)} роздільності × "
                            f"{C.LBP_WINDOWS} часові вікна × {block} кодів)",
                      xaxis_title="Індекс ознаки", yaxis_title="Нормована частота")
    st.plotly_chart(style(fig, 320), width="stretch")

# ============================================================================ Вкладка 3
with tab3:
    H = hadamard_codes(C.HADAMARD_ORDER)
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Heatmap(z=H, colorscale=DIVERGING, zmin=-1, zmax=1,
                                   colorbar=dict(title="", tickvals=[-1, 1]),
                                   hovertemplate="рядок %{y}, стовпець %{x}: %{z}<extra></extra>"))
        used = set(M["code_cols"].tolist())
        fig.update_layout(title=f"Матриця Адамара {C.HADAMARD_ORDER}×{C.HADAMARD_ORDER}<br>"
                                f"<sup>{len(used)} стовпців призначено особам як коди</sup>",
                          xaxis_title="Стовпець (код)", yaxis_title="Розряд коду", yaxis_autorange="reversed")
        st.plotly_chart(style(fig, 460), width="stretch")
    with right:
        order = np.argsort(M["code_subjects"])
        cols = M["code_cols"][order]
        P = H[:, cols]
        G = P.T @ P / C.HADAMARD_ORDER
        labels = [str(s) for s in M["code_subjects"][order]]
        fig = go.Figure(go.Heatmap(z=G, x=labels, y=labels, colorscale=DIVERGING, zmin=-1, zmax=1,
                                   hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>"))
        fig.update_layout(title="Ортогональність еталонів: hᵢᵀhⱼ / r<br><sup>одинична матриця = коди попарно ортогональні</sup>",
                          xaxis_title="Особа (запис)", yaxis_title="Особа (запис)", yaxis_autorange="reversed")
        st.plotly_chart(style(fig, 460), width="stretch")

    st.subheader("Динаміка онлайн-донавчання матриці W по чанках")
    agg = chunks.groupby("chunk").agg(r_m=("rank1", "mean"), r_lo=("rank1", "min"), r_hi=("rank1", "max"),
                                      e_m=("eer", "mean"), e_lo=("eer", "min"), e_hi=("eer", "max"),
                                      s_m=("rank1_seen_gallery", "mean"), n=("n_seen", "first"),
                                      subj=("n_subjects_seen", "mean"), tm=("train_time_s", "mean")).reset_index()
    xl = [f"Chunk {c}<br>({n} зразків)" for c, n in zip(agg.chunk, agg.n)]
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xl + xl[::-1], y=list(100 * agg.r_hi) + list(100 * agg.r_lo[::-1]),
                                 mode="lines", fill="toself", fillcolor="rgba(42,120,214,0.15)", line=dict(width=0),
                                 name=f"Мін–макс ({n_seeds} seed)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xl, y=100 * agg.r_m, name="Rank-1 (еталони: вся train)",
                                 mode="lines+markers", line=dict(color=BLUE, width=2), marker=dict(size=9)))
        fig.add_trace(go.Scatter(x=xl, y=100 * agg.s_m, name="Rank-1 (еталони: лише побачені)",
                                 mode="lines+markers", line=dict(color=AQUA, width=2, dash="dash"),
                                 marker=dict(size=9)))
        fig.add_hline(y=100 * PAPER["rank1"], line_dash="dot", line_color=GRAY,
                      annotation_text="Стаття: 99.15%", annotation_position="bottom right")
        fig.update_layout(title="Rank-1 точність після кожного чанку", yaxis_title="Rank-1, %",
                          hovermode="x unified")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xl + xl[::-1], y=list(100 * agg.e_hi) + list(100 * agg.e_lo[::-1]),
                                 mode="lines", fill="toself", fillcolor="rgba(235,104,52,0.15)", line=dict(width=0),
                                 name=f"Мін–макс ({n_seeds} seed)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xl, y=100 * agg.e_m, name="EER", mode="lines+markers",
                                 line=dict(color=ORANGE, width=2), marker=dict(size=9)))
        fig.add_hline(y=100 * PAPER["eer"], line_dash="dot", line_color=GRAY,
                      annotation_text="Стаття: 0.64%", annotation_position="top right")
        fig.update_layout(title="EER після кожного чанку", yaxis_title="EER, %", hovermode="x unified")
        st.plotly_chart(style(fig), width="stretch")

    tbl = agg[["chunk", "n", "subj", "r_m", "s_m", "e_m", "tm"]].copy()
    tbl[["r_m", "s_m", "e_m"]] = (100 * tbl[["r_m", "s_m", "e_m"]]).round(2)
    tbl["tm"] = (1000 * tbl["tm"]).round(2)
    tbl.columns = ["Чанк", "Зразків побачено", "Осіб побачено (сер.)", "Rank-1, %",
                   "Rank-1 (побачені), %", "EER, %", "Час навчання чанку, мс"]
    st.dataframe(tbl, hide_index=True, width="stretch")

    W = M["W"]
    dW = [np.linalg.norm(W[i] - W[i - 1]) / np.linalg.norm(W[i]) for i in range(1, len(W))]
    fig = go.Figure(go.Bar(x=[f"W({i}) → W({i + 1})" for i in range(1, len(W))], y=dW, marker_color=BLUE,
                           hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.update_layout(title=f"Відносна зміна проєкційної матриці W ({W.shape[1]}×{W.shape[2]}) між чанками, seed {C.SEED}",
                      yaxis_title="‖ΔW‖F / ‖W‖F")
    st.plotly_chart(style(fig, 300), width="stretch")


# ============================================================================ Вкладка 4
LIGHT_GRAY, INK = "#c3c2b7", "#52514e"


def subj_name(s) -> str:
    """Підпис особи: номер запису MIT-BIH (201 і 202 — одна людина)."""
    return "201+202" if int(s) == 201 else str(int(s))


@st.cache_data
def latent_distances(chunk: int, ref_mode: str):
    """Відстані тестових запитів до 47 еталонів після чанку `chunk`.

    ref_mode="mean": еталон — латентний вектор середнього навчального циклу (як у статті);
    ref_mode="code": еталон — сам код Адамара особи.
    """
    W = M["W"][chunk - 1].astype(np.float64)
    Q = M["Fte"].astype(np.float64) @ W
    if ref_mode == "mean":
        E = M["Fe"].astype(np.float64) @ W
    else:
        H = hadamard_codes(C.HADAMARD_ORDER)
        col = dict(zip(M["code_subjects"].tolist(), M["code_cols"].tolist()))
        E = np.stack([H[:, col[int(s)]] for s in M["e_ids"]])
    D = pairwise_dist(Q, E)
    vc = verification_curves(D, M["yte"], M["e_ids"])
    return D, vc


with tab4:
    yte, ytr, e_ids = M["yte"], M["ytr"], M["e_ids"]
    beats_te, beats_tr = M["beats_te"].astype(float), M["beats_tr"].astype(float)
    tb = (np.arange(C.BEAT_LEN) - C.BEAT_PRE) / C.FS * 1000
    mean_beat = {int(s): beats_tr[ytr == s].mean(0) for s in e_ids}

    st.caption(f"Основний seed = {C.SEED}. Кожен із {len(yte)} тестових циклів (5 на особу) порівнюється "
               f"з еталонами всіх {len(e_ids)} осіб у латентному просторі r = {C.R_DIM}.")
    c = st.columns([1, 1.4, 2])
    chunk = c[0].selectbox("Стан моделі після чанку", list(range(1, len(C.CHUNK_SIZES) + 1)),
                           index=len(C.CHUNK_SIZES) - 1)
    ref_label = c[1].radio("Еталон особи", ["Середній цикл (як у статті)", "Код Адамара"], horizontal=True)
    ref_mode = "mean" if ref_label.startswith("Середній") else "code"
    D, vc = latent_distances(chunk, ref_mode)
    gen, imp = vc["genuine"], vc["impostor"]
    pred = e_ids[np.argmin(D, 1)]
    thr = c[2].slider("Поріг прийняття (евклідова відстань)", float(min(gen.min(), imp.min())),
                      float(np.percentile(imp, 99)), float(vc["eer_thr"]), key=f"thr_{chunk}_{ref_mode}")
    far, frr = float((imp <= thr).mean()), float((gen > thr).mean())

    k = st.columns(4)
    k[0].metric("Rank-1", f"{100 * (pred == yte).mean():.2f}%")
    k[1].metric("EER", f"{100 * vc['eer']:.2f}%", help=f"Поріг EER = {vc['eer_thr']:.2f}")
    k[2].metric("FAR при порозі", f"{100 * far:.2f}%", help="Частка «чужих» пар, що пройшли поріг")
    k[3].metric("FRR при порозі", f"{100 * frr:.2f}%", help="Частка «своїх» пар, відхилених порогом")

    # ---------------------------------------------------------------- 1. загальний розподіл
    st.subheader("1. «Свої» проти «чужих»: розподіл відстаней")
    lo, hi = float(min(gen.min(), imp.min())), float(np.percentile(imp, 99.7))
    xs = np.linspace(lo, hi, 500)
    kg, ki = gaussian_kde(gen)(xs), gaussian_kde(imp)(xs)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=gen, histnorm="probability density", name=f"Genuine — «свої» ({len(gen)})",
                               marker_color=BLUE, opacity=0.35, xbins=dict(start=lo, end=hi, size=(hi - lo) / 60)))
    fig.add_trace(go.Histogram(x=imp, histnorm="probability density", name=f"Impostor — «чужі» ({len(imp)})",
                               marker_color=ORANGE, opacity=0.35, xbins=dict(start=lo, end=hi, size=(hi - lo) / 60)))
    fig.add_trace(go.Scatter(x=xs, y=kg, mode="lines", line=dict(color=BLUE, width=2.5), showlegend=False,
                             hovertemplate="d = %{x:.2f}<br>щільність «своїх» %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=ki, mode="lines", line=dict(color=ORANGE, width=2.5), showlegend=False,
                             hovertemplate="d = %{x:.2f}<br>щільність «чужих» %{y:.3f}<extra></extra>"))
    m_ = xs <= thr
    fig.add_trace(go.Scatter(x=xs[m_], y=ki[m_], fill="tozeroy", mode="none", fillcolor="rgba(235,104,52,0.45)",
                             name=f"FAR {100 * far:.1f}% — «чужі», прийняті", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs[~m_], y=kg[~m_], fill="tozeroy", mode="none", fillcolor="rgba(42,120,214,0.45)",
                             name=f"FRR {100 * frr:.1f}% — «свої», відхилені", hoverinfo="skip"))
    fig.add_vline(x=thr, line_dash="dash", line_color=INK, annotation_text=f"поріг {thr:.2f}",
                  annotation_position="top")
    fig.add_annotation(x=thr, y=1.02, yref="paper", xanchor="right", showarrow=False, text="← прийняти  ",
                       font=dict(color=INK))
    fig.add_annotation(x=thr, y=1.02, yref="paper", xanchor="left", showarrow=False, text="  відхилити →",
                       font=dict(color=INK))
    fig.update_layout(barmode="overlay", xaxis_title="Евклідова відстань запит → еталон",
                      yaxis_title="Щільність", margin=dict(t=90))
    st.plotly_chart(style(fig, 420).update_layout(margin=dict(t=90)), width="stretch")

    # ---------------------------------------------------------------- 2. окремий пацієнт
    st.subheader("2. Порівняння пацієнтів: ЕКГ і відстані")
    names = [subj_name(s) for s in e_ids]
    c = st.columns(2)
    a_name = c[0].selectbox("Пацієнт (запити)", names, index=0, key="pat_a")
    a = int(e_ids[names.index(a_name)])
    ia = np.flatnonzero(yte == a)
    Da = D[ia]                                            # 5 × 47
    own_col = int(np.flatnonzero(e_ids == a)[0])
    other = np.delete(np.arange(len(e_ids)), own_col)
    nearest_imp = int(other[np.argmin(Da[:, other].mean(0))])
    b_name = c[1].selectbox("Порівняти з пацієнтом", names, index=nearest_imp, key=f"pat_b_{a}",
                            help="За замовчуванням — найближчий «чужий» еталон для обраного пацієнта")
    b = int(e_ids[names.index(b_name)])
    b_col = names.index(b_name)

    correct = int((pred[ia] == a).sum())
    own_rank = int((Da.mean(0) < Da[:, own_col].mean()).sum()) + 1
    accepted = int((Da[:, own_col] <= thr).sum())
    k = st.columns(4)
    k[0].metric(f"Rank-1 для {a_name}", f"{correct} / {len(ia)}")
    k[1].metric("Свій еталон у рейтингу", f"#{own_rank} з {len(e_ids)}", help="За середньою відстанню 5 запитів")
    k[2].metric("Прийнято порогом («свої»)", f"{accepted} / {len(ia)}")
    k[3].metric(f"Відстань до {b_name} − до себе", f"{Da[:, b_col].mean() - Da[:, own_col].mean():+.2f}",
                help="Додатне значення — запити ближчі до свого еталона, ніж до порівнюваного")

    # ЕКГ двох пацієнтів поруч + накладення середніх
    ya = np.concatenate([beats_tr[ytr == a], beats_te[yte == a], beats_tr[ytr == b], beats_te[yte == b]])
    yr = [float(ya.min()) - 0.1, float(ya.max()) + 0.1]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=(f"Пацієнт {a_name}", f"Пацієнт {b_name}", "Еталони поруч"))
    for col, s, color in [(1, a, BLUE), (2, b, ORANGE)]:
        for j, bt in enumerate(beats_tr[ytr == s]):
            fig.add_trace(go.Scatter(x=tb, y=bt, mode="lines", line=dict(color=LIGHT_GRAY, width=1),
                                     name="Навчальні цикли (7)", legendgroup="tr", showlegend=(col == 1 and j == 0),
                                     hoverinfo="skip"), 1, col)
        for j, bt in enumerate(beats_te[yte == s]):
            fig.add_trace(go.Scatter(x=tb, y=bt, mode="lines", line=dict(color=color, width=1), opacity=0.6,
                                     name=f"Тестові цикли {subj_name(s)} (5)", showlegend=(j == 0),
                                     hoverinfo="skip"), 1, col)
        fig.add_trace(go.Scatter(x=tb, y=mean_beat[s], mode="lines", line=dict(color=color, width=3),
                                 name=f"Еталон {subj_name(s)} (середній цикл)",
                                 hovertemplate="%{x:.0f} мс: %{y:.2f} мВ<extra></extra>"), 1, col)
        fig.add_trace(go.Scatter(x=tb, y=mean_beat[s], mode="lines", line=dict(color=color, width=3),
                                 showlegend=False, hovertemplate=f"{subj_name(s)}: %{{y:.2f}} мВ<extra></extra>"), 1, 3)
    for col in (1, 2, 3):
        fig.update_xaxes(title_text="мс від R-піку", row=1, col=col)
    fig.update_yaxes(title_text="мВ", range=yr, row=1, col=1)
    st.plotly_chart(style(fig, 400).update_layout(legend=dict(y=-0.25, yanchor="top"), margin=dict(b=80)),
                    width="stretch")

    # Відстані до всіх 47 еталонів, від найближчого
    order = np.argsort(Da.mean(0))
    colors = [BLUE if i == own_col else ORANGE if i == b_col else LIGHT_GRAY for i in order]
    fig = go.Figure(go.Bar(
        x=[names[i] for i in order], y=Da.mean(0)[order], marker_color=colors,
        error_y=dict(type="data", symmetric=False, array=(Da.max(0) - Da.mean(0))[order],
                     arrayminus=(Da.mean(0) - Da.min(0))[order], color=INK, thickness=1),
        customdata=np.stack([Da.min(0)[order], Da.max(0)[order]], 1),
        hovertemplate="еталон %{x}<br>середня %{y:.2f} (мін %{customdata[0]:.2f}, макс %{customdata[1]:.2f})"
                      "<extra></extra>"))
    fig.add_hline(y=thr, line_dash="dash", line_color=INK, annotation_text=f"поріг {thr:.2f}",
                  annotation_position="top left")
    fig.update_layout(title=f"Відстані 5 тестових циклів пацієнта {a_name} до еталонів усіх {len(e_ids)} осіб"
                            f"<br><sup>відсортовано від найближчого; синій — свій еталон, помаранчевий — {b_name}, "
                            "риски — мін…макс по 5 циклах</sup>",
                      xaxis_title="Еталон (запис MIT-BIH)", yaxis_title="Евклідова відстань",
                      xaxis_type="category", bargap=0.25)
    st.plotly_chart(style(fig, 400), width="stretch")

    # Кожен тестовий цикл окремо: ЕКГ + відстані
    st.markdown(f"**Кожен тестовий цикл пацієнта {a_name}:** чорний — запит, синій — свій еталон, "
                "помаранчевий — еталон, який обрала модель (якщо помилка), сірий пунктир — "
                f"еталон {b_name}.")
    fig = make_subplots(rows=1, cols=len(ia), shared_yaxes=True, horizontal_spacing=0.02,
                        subplot_titles=[("✅ " if pred[q] == a else "❌ ") + f"цикл {j + 1}: → {subj_name(pred[q])}"
                                        for j, q in enumerate(ia)])
    rows = []
    for j, q in enumerate(ia):
        p = int(pred[q])
        fig.add_trace(go.Scatter(x=tb, y=mean_beat[b], mode="lines", line=dict(color=GRAY, width=1.5, dash="dot"),
                                 showlegend=False, hoverinfo="skip"), 1, j + 1)
        fig.add_trace(go.Scatter(x=tb, y=mean_beat[a], mode="lines", line=dict(color=BLUE, width=2.5),
                                 showlegend=False, hoverinfo="skip"), 1, j + 1)
        if p != a:
            fig.add_trace(go.Scatter(x=tb, y=mean_beat[p], mode="lines", line=dict(color=ORANGE, width=2.5),
                                     showlegend=False, hoverinfo="skip"), 1, j + 1)
        fig.add_trace(go.Scatter(x=tb, y=beats_te[q], mode="lines", line=dict(color="#0b0b0b", width=1.3),
                                 showlegend=False, hovertemplate="%{x:.0f} мс: %{y:.2f} мВ<extra></extra>"), 1, j + 1)
        d_row = D[q]
        rows.append({"Цикл": j + 1, "До свого (" + a_name + ")": d_row[own_col],
                     "До " + b_name: d_row[b_col],
                     "Найближчий чужий": subj_name(e_ids[other[np.argmin(d_row[other])]]),
                     "Відстань до нього": d_row[other].min(),
                     "Ранг свого": int((d_row < d_row[own_col]).sum()) + 1,
                     "Rank-1 прогноз": subj_name(p),
                     "Верифікація (поріг)": "прийнято" if d_row[own_col] <= thr else "відхилено"})
    fig.update_yaxes(range=yr)
    fig.update_xaxes(showticklabels=False)
    fig.update_annotations(font_size=12)
    st.plotly_chart(style(fig, 260).update_layout(margin=dict(t=50)), width="stretch")
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")

    # ---------------------------------------------------------------- 3. усі пацієнти
    st.subheader("3. Усі пацієнти: запас розділення")
    own_d = np.array([D[yte == s][:, i].mean() for i, s in enumerate(e_ids)])
    imp_d = np.array([np.delete(D[yte == s], i, 1).min(1).mean() for i, s in enumerate(e_ids)])
    acc_s = np.array([(pred[yte == s] == s).mean() for s in e_ids])
    o = np.argsort(imp_d - own_d)
    fig = go.Figure()
    for n_, i in enumerate(o):
        fig.add_trace(go.Scatter(x=[own_d[i], imp_d[i]], y=[names[i]] * 2, mode="lines",
                                 line=dict(color=LIGHT_GRAY if names[i] != a_name else INK, width=2),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=own_d[o], y=[names[i] for i in o], mode="markers", name="До свого еталона",
                             marker=dict(color=BLUE, size=9, line=dict(color="white", width=1.5)),
                             customdata=100 * acc_s[o],
                             hovertemplate="%{y}: до свого %{x:.2f}<br>Rank-1 %{customdata:.0f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=imp_d[o], y=[names[i] for i in o], mode="markers",
                             name="До найближчого чужого",
                             marker=dict(color=ORANGE, size=9, line=dict(color="white", width=1.5)),
                             hovertemplate="%{y}: до найближчого чужого %{x:.2f}<extra></extra>"))
    fig.add_vline(x=thr, line_dash="dash", line_color=INK, annotation_text=f"поріг {thr:.2f}")
    fig.update_layout(title="Середня відстань тестових циклів кожного пацієнта: до свого vs до найближчого чужого"
                            "<br><sup>угорі — пацієнти, яких найлегше сплутати (помаранчева точка лівіше "
                            "синьої = частіше помилка)</sup>",
                      xaxis_title="Евклідова відстань", yaxis=dict(type="category", autorange="reversed",
                                                                  tickfont=dict(size=10)))
    st.plotly_chart(style(fig, 900), width="stretch")

    left, right = st.columns(2)
    lab = names
    with left:
        avg = np.stack([D[yte == s].mean(0) for s in e_ids])
        fig = go.Figure(go.Heatmap(z=avg, x=lab, y=lab, colorscale=SEQ_BLUE_R, colorbar=dict(title="відстань"),
                                   hovertemplate="запит %{y} → еталон %{x}: %{z:.2f}<extra></extra>"))
        ra = names.index(a_name)
        fig.add_shape(type="rect", x0=-0.5, x1=len(lab) - 0.5, y0=ra - 0.5, y1=ra + 0.5,
                      line=dict(color=ORANGE, width=2))
        fig.update_layout(title=f"Матриця відстаней запит → еталон<br><sup>темніше = ближче; рамка — пацієнт "
                                f"{a_name}</sup>", xaxis_title="Еталон", yaxis_title="Запит (особа)",
                          xaxis_type="category", yaxis_type="category", yaxis_autorange="reversed")
        st.plotly_chart(style(fig, 560), width="stretch")
    with right:
        cm = pd.crosstab(pd.Categorical(yte, e_ids), pd.Categorical(pred, e_ids), dropna=False).to_numpy()
        fig = go.Figure(go.Heatmap(z=cm, x=lab, y=lab, colorscale=SEQ_BLUE, zmin=0, zmax=C.N_TEST,
                                   colorbar=dict(title="к-сть"),
                                   hovertemplate="справжня %{y} → прогноз %{x}: %{z}<extra></extra>"))
        fig.update_layout(title=f"Матриця плутанини Rank-1<br><sup>точність {100 * (pred == yte).mean():.2f}%"
                                "</sup>", xaxis_title="Прогноз", yaxis_title="Справжня особа",
                          xaxis_type="category", yaxis_type="category", yaxis_autorange="reversed")
        st.plotly_chart(style(fig, 560), width="stretch")

    # ---------------------------------------------------------------- 4. ROC / DET
    st.subheader("4. Криві ROC і DET")
    left, right = st.columns(2)
    FAR, FRR = vc["far"], vc["frr"]
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=100 * FAR, y=100 * (1 - FRR), name="ROC", mode="lines",
                                 line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Випадковий", mode="lines",
                                 line=dict(color=GRAY, dash="dot", width=1)))
        fig.add_trace(go.Scatter(x=[100 * far], y=[100 * (1 - frr)], mode="markers", name="Поточний поріг",
                                 marker=dict(color=ORANGE, size=11, line=dict(color="white", width=2))))
        auc = float(np.trapezoid(1 - FRR, FAR))
        fig.update_layout(title=f"ROC (AUC = {auc:.4f})", xaxis_title="FAR, %", yaxis_title="GAR = 1 − FRR, %")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        eps = 1e-4
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=100 * np.clip(FAR, eps, 1), y=100 * np.clip(FRR, eps, 1), name="DET",
                                 mode="lines", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=[0.01, 100], y=[0.01, 100], name="FAR = FRR", mode="lines",
                                 line=dict(color=GRAY, dash="dot", width=1)))
        fig.add_trace(go.Scatter(x=[100 * vc["eer"]], y=[100 * vc["eer"]], mode="markers",
                                 name=f"EER = {100 * vc['eer']:.2f}%",
                                 marker=dict(color=ORANGE, size=11, line=dict(color="white", width=2))))
        fig.add_trace(go.Scatter(x=[100 * max(far, eps)], y=[100 * max(frr, eps)], mode="markers",
                                 name="Поточний поріг", marker=dict(color=INK, size=9, symbol="diamond")))
        fig.update_xaxes(type="log", title="FAR, % (лог.)")
        fig.update_yaxes(type="log", title="FRR, % (лог.)")
        fig.update_layout(title="DET-крива (FAR проти FRR)")
        st.plotly_chart(style(fig), width="stretch")


# ============================================================================ Вкладка 5
TYPE_COLOR = {"N": BLUE, "L": ORANGE, "R": AQUA, "/": "#eda100", "A": "#e87ba4"}
TYPE_UA = {"N": "норма (N)", "L": "блокада ЛНПГ (L)", "R": "блокада ПНПГ (R)", "/": "стимульований (/)",
           "A": "передсердна ЕС (A)"}


@st.cache_data
def load_identification():
    """Результати src.identification: по пацієнтах, CMC, найчастіші помилки."""
    return (pd.read_csv(C.RESULTS_DIR / "identification_per_patient.csv"),
            pd.read_csv(C.RESULTS_DIR / "identification_cmc.csv"),
            pd.read_csv(C.RESULTS_DIR / "identification_top_confusions.csv"))


with tab5:
    pp, cmc, top = load_identification()
    cm_ = cmc.groupby("k").rate.agg(["mean", "std"])
    st.caption("Кожен пацієнт: 10 seed × 5 тестових циклів = 50 запитів, кожен проти еталонів усіх 47 осіб "
               "(модель після 5-го чанку).")
    k = st.columns(5)
    k[0].metric("Rank-1", f"{100 * cm_.loc[1, 'mean']:.2f}%", help=f"SD {100 * cm_.loc[1, 'std']:.2f} між seed")
    k[1].metric("Rank-5", f"{100 * cm_.loc[5, 'mean']:.2f}%")
    k[2].metric("Rank-10", f"{100 * cm_.loc[10, 'mean']:.2f}%")
    k[3].metric("Rank-1 ≥ 90%", f"{(pp.rank1 >= 0.9).sum()} / 47", help="Кількість пацієнтів")
    k[4].metric("Rank-1 < 50%", f"{(pp.rank1 < 0.5).sum()} / 47", help="Кількість пацієнтів")

    left, right = st.columns([1, 2])
    with left:
        a_ = cm_.loc[:20]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(a_.index) + list(a_.index[::-1]),
                                 y=list(100 * (a_["mean"] + a_["std"])) + list(100 * (a_["mean"] - a_["std"]))[::-1],
                                 mode="lines", fill="toself", fillcolor="rgba(42,120,214,0.15)", line=dict(width=0),
                                 name="± SD", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=a_.index, y=100 * a_["mean"], mode="lines+markers", name="CMC",
                                 line=dict(color=BLUE, width=2), marker=dict(size=6),
                                 hovertemplate="Rank-%{x}: %{y:.2f}%<extra></extra>"))
        fig.update_layout(title="Крива CMC", xaxis_title="Ранг k", yaxis_title="Ідентифіковано, %",
                          yaxis_range=[70, 100])
        st.plotly_chart(style(fig, 380), width="stretch")
    with right:
        p_ = pp.sort_values("rank1", ascending=False)
        fig = go.Figure()
        for t in TYPE_UA:
            g = p_[p_.dominant_type == t]
            if len(g):
                fig.add_trace(go.Bar(x=g.patient.astype(str), y=100 * g.rank1, name=TYPE_UA[t],
                                     marker_color=TYPE_COLOR[t],
                                     customdata=np.stack([100 * g.rank5, g.margin, g.most_confused_with], 1),
                                     hovertemplate="пацієнт %{x}<br>Rank-1 %{y:.0f}%, Rank-5 %{customdata[0]:.0f}%"
                                                   "<br>запас %{customdata[1]:.2f}<br>плутається з "
                                                   "%{customdata[2]}<extra></extra>"))
        fig.add_hline(y=100 * pp.rank1.mean(), line_dash="dash", line_color=GRAY,
                      annotation_text=f"середнє {100 * pp.rank1.mean():.1f}%")
        fig.update_layout(title="Rank-1 кожного пацієнта (колір — домінантний тип удару)", yaxis_title="Rank-1, %",
                          xaxis=dict(type="category", categoryorder="array",
                                     categoryarray=p_.patient.astype(str).tolist(), tickfont=dict(size=10)),
                          bargap=0.2)
        st.plotly_chart(style(fig, 380), width="stretch")

    st.subheader("Пацієнт крупним планом")
    names5 = pp.sort_values("rank1").patient.astype(str).tolist()
    sel = st.selectbox("Пацієнт (від найгіршого до найкращого)", names5, key="id_pat")
    r = pp[pp.patient.astype(str) == sel].iloc[0]
    k = st.columns(5)
    k[0].metric("Rank-1", f"{100 * r.rank1:.0f}%", help=f"SD між seed {100 * r.rank1_sd_seeds:.0f} п.п.")
    k[1].metric("Rank-5", f"{100 * r.rank5:.0f}%")
    k[2].metric("Ранг свого еталона", f"{r.mean_rank:.2f}", help="Середній по 50 запитах")
    k[3].metric("Запас розділення", f"{r.margin:+.2f}", help="d(найближчий чужий) − d(свій), середнє")
    k[4].metric("Чутливість детекції R", f"{100 * r.rpeak_Se:.2f}%")
    st.caption(f"Відведення {r.lead}; домінантний тип удару — {TYPE_UA.get(r.dominant_type, r.dominant_type)} "
               f"({100 * r.dominant_share:.1f}% циклів запису); найчастіше плутається з "
               f"**{r.most_confused_with}** ({r.n_confused} з 50 запитів).")
    ids5 = {("201+202" if int(s_) == 201 else str(int(s_))): int(s_) for s_ in M["e_ids"]}
    s_a = ids5[sel]
    tb5 = (np.arange(C.BEAT_LEN) - C.BEAT_PRE) / C.FS * 1000
    fig = go.Figure()
    for j, b_ in enumerate(M["beats_te"][M["yte"] == s_a]):
        fig.add_trace(go.Scatter(x=tb5, y=b_, mode="lines", line=dict(color="#0b0b0b", width=1), opacity=0.6,
                                 name="тестові цикли (seed 0)", showlegend=j == 0, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=tb5, y=M["beats_tr"][M["ytr"] == s_a].mean(0), mode="lines",
                             line=dict(color=BLUE, width=3), name=f"еталон {sel}"))
    if r.most_confused_with != "—":
        o_ = ids5[str(r.most_confused_with)]
        fig.add_trace(go.Scatter(x=tb5, y=M["beats_tr"][M["ytr"] == o_].mean(0), mode="lines",
                                 line=dict(color=ORANGE, width=2.5, dash="dash"),
                                 name=f"еталон {r.most_confused_with} (найчастіша помилка)"))
    fig.update_layout(title=f"ЕКГ пацієнта {sel} та пацієнта, з яким його найчастіше плутають",
                      xaxis_title="мс від R-піку", yaxis_title="мВ", hovermode="x unified")
    st.plotly_chart(style(fig, 380), width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("**Найчастіші помилки ідентифікації** (із 50 запитів)")
        st.dataframe(top.rename(columns={"pair": "справжній → прогноз", "count": "кількість"}), hide_index=True,
                     width="stretch")
    with right:
        fig = go.Figure(go.Scatter(x=100 * pp.rpeak_Se, y=100 * pp.rank1, mode="markers", text=pp.patient,
                                   marker=dict(color=BLUE, size=9, line=dict(color="white", width=1)),
                                   hovertemplate="пацієнт %{text}<br>Se %{x:.2f}%<br>Rank-1 %{y:.0f}%"
                                                 "<extra></extra>"))
        cor = json.load(open(C.RESULTS_DIR / "identification_correlations.json"))
        fig.update_layout(title=f"Rank-1 vs якість детекції R-піків<br><sup>Спірмен ρ = {cor['rho_se']:.2f}, "
                                f"p = {cor['p_se']:.1e}</sup>",
                          xaxis_title="Чутливість детекції R-піків, %", yaxis_title="Rank-1, %")
        st.plotly_chart(style(fig, 360), width="stretch")

    st.markdown("**Повна таблиця 47 пацієнтів** (клікніть заголовок, щоб відсортувати)")
    t_ = pp[["patient", "lead", "dominant_type", "dominant_share", "rank1", "rank1_sd_seeds", "rank5", "mean_rank",
             "d_own", "d_nearest_impostor", "margin", "eer_vs_nearest", "most_confused_with", "n_confused",
             "rpeak_Se"]].copy()
    for c_ in ["dominant_share", "rank1", "rank1_sd_seeds", "rank5", "eer_vs_nearest", "rpeak_Se"]:
        t_[c_] = 100 * t_[c_]
    t_.columns = ["Пацієнт", "Відв.", "Тип", "Частка типу, %", "Rank-1, %", "SD, п.п.", "Rank-5, %", "Сер. ранг",
                  "d свій", "d найбл. чужий", "Запас", "EER*, %", "Плутається з", "Разів", "Se R-піків, %"]
    st.dataframe(t_.round(2), hide_index=True, width="stretch", height=420)
    st.caption("EER* — EER пацієнта проти його найближчого чужого еталона (песимістична оцінка). "
               "Повний аналіз — у REPORT.md.")
