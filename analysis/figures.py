"""
Figuras para o artigo. Convenções:
  - PDF vetorial, fontes TrueType embebidas (pdf.fonttype 42, exigido por IEEE/Elsevier)
  - largura de 1 coluna (3.5") ou 2 colunas (7.16") do template IEEE
  - fonte 8 pt, sem título dentro da figura (o título vai na legenda do artigo)
  - paleta Okabe-Ito (legível por daltónicos)
  - estilo limpo: sem caixas, grelha leve só num eixo, valores escritos junto aos pontos
  - IC 95% só aparece com >= 3 runs (metrics.MIN_RUNS_CI); com menos mostram-se os runs
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from metrics import classification_metrics, confusion, mean_ci, SAFE

COL1, COL2 = 3.5, 7.16  # polegadas

# Okabe-Ito
COLORS = {"local": "#8C8C8C", "gossip": "#0072B2", "federated": "#E69F00", "extra": "#009E73",
          "bad": "#D55E00"}
SERIES_LABEL = {"local": "Local (1 câmara)", "gossip": "Consenso GL", "federated": "Consenso FL"}
INK, GRID = "#333333", "#E6E6E6"

# Nomes curtos para os eixos (editar à vontade, ex: para inglês no artigo)
SHORT_NAMES = {
    "SAFE": "SAFE",
    "PERIGO_GRUA": "CRANE",
    "QUEDA_DETETADA": "FALL",
    "SINAL_SOS": "SOS",
    "ZONA_FORKLIFT": "FORKLIFT",
    "PROXIMIDADE_MAQUINA": "MACHINE",
    "INTRUSAO": "INTRUSION",
    # regras v2
    "QUEDA": "FALL",
    "BRACO_ESTENDIDO": "REACH",
}

METRIC_LABELS = {
    "macro_f1": "Macro-F1",
    "balanced_accuracy": "Balanced acc.",
    "mcc": "MCC",
    "danger_recall": "Danger recall",
}


def paper_style():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#B0B0B0", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4,
        "legend.frameon": False, "axes.titleweight": "bold", "axes.titlepad": 6,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def _short(classes):
    return [SHORT_NAMES.get(c, c) for c in classes]


def _save(fig, out_dir, name):
    path = out_dir / f"{name}.pdf"
    fig.savefig(path)
    fig.savefig(out_dir / f"{name}.png")  # pré-visualização rápida
    plt.close(fig)
    return path


def _modes(df, col="mode"):
    return [m for m in ("gossip", "federated") if m in set(df[col])]


# ---------------------------------------------------------------------------
# 1. Local -> consenso, emparelhado por run (o local de cada run contra o consenso do MESMO run)
# ---------------------------------------------------------------------------
def fig_local_vs_consensus(per_run, out_dir, metrics=tuple(METRIC_LABELS), name="fig1_local_vs_consensus"):
    """
    Gráfico de halteres: por métrica, ponto cinzento = local, ponto colorido = consenso,
    seta entre eles = ganho. Um painel por modo (GL | FL).
    per_run: 1 linha por (run_id, série), com as colunas mode e as métricas.
    """
    modes = _modes(per_run)
    if not modes:
        return None
    fig, axes = plt.subplots(1, len(modes), figsize=(COL1 * 0.62 * len(modes) + 0.5, 0.42 * len(metrics) + 0.55),
                             sharey=True, squeeze=False)
    y = np.arange(len(metrics))[::-1]
    for ax, mode in zip(axes[0], modes):
        runs = per_run[per_run["mode"] == mode]
        local = runs[runs["series"] == "local"]
        cons = runs[runs["series"] == mode]
        n = cons["run_id"].nunique()
        for yi, m in zip(y, metrics):
            (lm, lh), (cm, ch) = mean_ci(local[m]), mean_ci(cons[m])
            if np.isnan(lm) or np.isnan(cm):
                continue
            ax.annotate("", xy=(cm, yi), xytext=(lm, yi),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=1.1,
                                        color=COLORS[mode], alpha=0.45, shrinkA=4, shrinkB=4))
            for v, h, c in ((lm, lh, COLORS["local"]), (cm, ch, COLORS[mode])):
                if not np.isnan(h):
                    ax.plot([v - h, v + h], [yi, yi], color=c, lw=2.5, alpha=0.3, solid_capstyle="round")
            if n < 3:  # poucos runs: mostrar cada run em vez de um IC sem significado
                ax.scatter(local[m], [yi] * len(local), s=6, color=COLORS["local"], alpha=0.35, lw=0)
                ax.scatter(cons[m], [yi] * len(cons), s=6, color=COLORS[mode], alpha=0.35, lw=0)
            ax.scatter([lm], [yi], s=28, color=COLORS["local"], zorder=3, lw=0)
            ax.scatter([cm], [yi], s=34, color=COLORS[mode], zorder=3, edgecolor="white", lw=0.6)
            left, right = (lm, cm) if lm <= cm else (cm, lm)
            ax.text(left - 0.03, yi, f"{(lm if lm <= cm else cm):.2f}", ha="right", va="center", fontsize=6.5,
                    color=COLORS["local"] if lm <= cm else COLORS[mode])
            ax.text(right + 0.03, yi, f"{(cm if lm <= cm else lm):.2f}", ha="left", va="center", fontsize=6.5,
                    color=COLORS[mode] if lm <= cm else COLORS["local"], fontweight="bold" if lm <= cm else None)
        ax.set_xlim(-0.12, 1.15)
        ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(-0.6, len(metrics) - 0.4)
        ax.xaxis.grid(True)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{SERIES_LABEL[mode]}  ·  {n} run{'s' if n != 1 else ''}", color=COLORS[mode], loc="left",
                     fontsize=8)
    axes[0][0].set_yticks(y, [METRIC_LABELS[m] for m in metrics])
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS["local"], label="Local (1 câmara)"),
               plt.Line2D([], [], marker="o", ls="", color=INK, label="Consenso (mesmo run)")]
    fig.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0), handletextpad=0.2)
    fig.tight_layout()
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# 2. Matrizes de confusão: local vs consenso, lado a lado
# ---------------------------------------------------------------------------
def _cmap(color):
    return LinearSegmentedColormap.from_list("c", ["#FFFFFF", color])


def fig_confusion(df, classes, mode, out_dir):
    sub = df[df["mode"] == mode]
    if sub.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(COL1 * 1.35, 1.95), sharey=True)
    for ax, col, title, color in zip(axes, ["local_pred", "global_pred"],
                                     ["Local (1 câmara)", SERIES_LABEL.get(mode, mode)],
                                     [COLORS["local"], COLORS.get(mode, COLORS["gossip"])]):
        cm = confusion(sub["GLOBAL_STATUS"], sub[col], classes)
        support = cm.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            norm = np.where(support > 0, cm / support, 0.0)
        ax.imshow(norm, vmin=0, vmax=1, cmap=_cmap(color))
        for i in range(len(classes)):
            for j in range(len(classes)):
                if support[i, 0] == 0:
                    continue
                if cm[i, j] or i == j:
                    dark = norm[i, j] > 0.55
                    ax.text(j, i - 0.12, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
                            fontweight="bold" if i == j else None, color="white" if dark else INK)
                    ax.text(j, i + 0.24, f"{norm[i, j]:.0%}", ha="center", va="center", fontsize=5,
                            color="white" if dark else "#777777")
        # linhas sem amostras no ground truth: assinaladas em vez de parecerem "erros"
        for i in np.where(support[:, 0] == 0)[0]:
            ax.text((len(classes) - 1) / 2, i, "sem amostras", ha="center", va="center", fontsize=5.5,
                    color="#AAAAAA", style="italic")
        ax.set_xlim(-0.5, len(classes) - 0.5)
        ax.set_ylim(len(classes) - 0.5, -0.5)
        ax.set_xticks(range(len(classes)), _short(classes))
        ax.set_yticks(range(len(classes)), _short(classes))
        ax.set_xticks(np.arange(-0.5, len(classes)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(classes)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("Previsto")
        ax.set_title(title, color=color, fontsize=8)
    axes[0].set_ylabel("Real (ground truth)")
    fig.tight_layout(w_pad=1.2)
    return _save(fig, out_dir, f"fig2_confusion_{mode}")


# ---------------------------------------------------------------------------
# 3. Correções vs regressões do consenso, por classe real
# ---------------------------------------------------------------------------
def fig_corrections(df, classes, out_dir):
    modes = _modes(df)
    if not modes:
        return None
    counts = {}
    for mode in modes:
        sub = df[df["mode"] == mode]
        local_ok = sub["local_pred"] == sub["GLOBAL_STATUS"]
        global_ok = sub["global_pred"] == sub["GLOBAL_STATUS"]
        counts[mode] = (sub[~local_ok & global_ok]["GLOBAL_STATUS"].value_counts(),
                        sub[local_ok & ~global_ok]["GLOBAL_STATUS"].value_counts())
    shown = [c for c in classes if any(fix.get(c, 0) or bad.get(c, 0) for fix, bad in counts.values())]
    if not shown:
        return None
    lim = max(max(fix.max() if len(fix) else 0, bad.max() if len(bad) else 0) for fix, bad in counts.values())
    lim = lim * 1.35 + 1

    fig, axes = plt.subplots(1, len(modes), figsize=(COL1 * 0.62 * len(modes) + 0.4, 0.3 * len(shown) + 0.7),
                             sharey=True, squeeze=False)
    y = np.arange(len(shown))[::-1]
    for ax, mode in zip(axes[0], modes):
        fix, bad = counts[mode]
        f = np.array([fix.get(c, 0) for c in shown])
        b = np.array([bad.get(c, 0) for c in shown])
        ax.barh(y, f, height=0.55, color=COLORS["extra"])
        ax.barh(y, -b, height=0.55, color=COLORS["bad"])
        for yi, fv, bv in zip(y, f, b):
            if fv:
                ax.text(fv + lim * 0.03, yi, str(fv), va="center", ha="left", fontsize=6.5, color=COLORS["extra"])
            if bv:
                ax.text(-bv - lim * 0.03, yi, str(bv), va="center", ha="right", fontsize=6.5, color=COLORS["bad"])
        ax.axvline(0, color="#B0B0B0", linewidth=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_xticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        net = f.sum() - b.sum()
        ax.set_title(f"{SERIES_LABEL[mode]}  ·  saldo {net:+d}", color=COLORS[mode], loc="left", fontsize=8)
        ax.text(-lim, -0.85, "← piorou", ha="left", fontsize=6, color=COLORS["bad"])
        ax.text(lim, -0.85, "corrigiu →", ha="right", fontsize=6, color=COLORS["extra"])
    axes[0][0].set_yticks(y, _short(shown))
    axes[0][0].set_ylim(-1.1, len(shown) - 0.4)
    fig.tight_layout()
    return _save(fig, out_dir, "fig3_corrections")


# ---------------------------------------------------------------------------
# 4. Latência predição -> decisão global (ECDF), GL vs FL
# ---------------------------------------------------------------------------
def fig_latency(df, out_dir):
    if not {"pred_ts", "decision_ts"}.issubset(df.columns):
        return None
    lat = df.drop_duplicates(["device", "pred_ts"]).assign(latency=lambda d: d["decision_ts"] - d["pred_ts"])
    fig, ax = plt.subplots(figsize=(COL1, 1.8))
    for mode in ("gossip", "federated"):
        v = np.sort(lat.loc[lat["mode"] == mode, "latency"].dropna().values)
        if not len(v):
            continue
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COLORS[mode], lw=1.4,
                label=f"{SERIES_LABEL[mode]} · mediana {np.median(v) * 1000:.0f} ms")
        med = np.median(v)
        ax.plot([med, med], [0, 0.5], color=COLORS[mode], lw=0.7, ls=(0, (2, 2)))
        ax.scatter([med], [0.5], s=14, color=COLORS[mode], zorder=3, edgecolor="white", lw=0.5)
    ax.legend(loc="lower right", handlelength=1.2)
    ax.set_xlabel("Latência predição → decisão global (s)")
    ax.set_ylabel("Fração de decisões")
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.5, 1])
    ax.yaxis.grid(True)
    ax.set_xlim(left=0)
    return _save(fig, out_dir, "fig4_latency_ecdf")


# ---------------------------------------------------------------------------
# 5. Comparação de métodos de consenso (recalculados offline, mesmos dados)
# ---------------------------------------------------------------------------
def fig_methods(method_scores, out_dir, metric="macro_f1"):
    """Pontos horizontais por método; linha tracejada = local (referência)."""
    methods = list(dict.fromkeys(method_scores["method"]))
    stats_ = {m: mean_ci(method_scores.loc[method_scores["method"] == m, metric]) for m in methods}
    others = [m for m in methods if m != "local"]
    fig, ax = plt.subplots(figsize=(COL1, 0.26 * len(others) + 0.6))
    y = np.arange(len(others))[::-1]
    if "local" in stats_:
        ax.axvline(stats_["local"][0], color=COLORS["local"], ls=(0, (3, 2)), lw=0.9)
        ax.text(stats_["local"][0], len(others) - 0.35, f" local {stats_['local'][0]:.2f}", fontsize=6.5,
                color=COLORS["local"], va="bottom", ha="left")
    for yi, m in zip(y, others):
        mean, half = stats_[m]
        ax.plot([0, mean], [yi, yi], color=GRID, lw=1.2, zorder=1)
        if not np.isnan(half):
            ax.plot([mean - half, mean + half], [yi, yi], color=COLORS["gossip"], lw=2.5, alpha=0.3)
        ax.scatter([mean], [yi], s=30, color=COLORS["gossip"], zorder=3, edgecolor="white", lw=0.6)
        ax.text(mean + 0.03, yi, f"{mean:.2f}", va="center", fontsize=6.5, color=COLORS["gossip"])
    ax.set_yticks(y, others)
    ax.set_xlim(0, 1.1)
    ax.set_ylim(-0.6, len(others) - 0.1)
    ax.set_xlabel(METRIC_LABELS.get(metric, metric))
    ax.xaxis.grid(True)
    ax.spines["left"].set_visible(False)
    return _save(fig, out_dir, "fig5_consensus_methods")


def run_metrics(df, classes, pred_col, gt_col="GLOBAL_STATUS"):
    """Métricas por run_id (cada run = uma repetição), contra o ground truth gt_col."""
    rows = []
    for run_id, sub in df.groupby("run_id"):
        m = classification_metrics(sub[gt_col], sub[pred_col], classes)
        m["run_id"] = run_id
        m["mode"] = sub["mode"].iloc[0]
        rows.append(m)
    return pd.DataFrame(rows)


# ===========================================================================
# Figuras "narrativas" (só matplotlib)
# ===========================================================================
CLASS_COLORS = {"SAFE": "#EDEDED", "QUEDA": "#D55E00", "QUEDA_DETETADA": "#D55E00",
                "SINAL_SOS": "#CC79A7", "BRACO_ESTENDIDO": "#56B4E9"}
_OTHER = ["#009E73", "#F0E442", "#0072B2", "#E69F00"]


def _class_color(c, i=0):
    return CLASS_COLORS.get(c, _OTHER[i % len(_OTHER)])


def _segments(t, labels, gap_max):
    """Converte amostras (t, classe) em segmentos [início, duração, classe] até à amostra seguinte."""
    t = np.asarray(t, dtype=float)
    if len(t) == 0:
        return []
    dt = np.diff(t, append=t[-1] + np.median(np.diff(t)) if len(t) > 1 else t[-1] + 1)
    dt = np.minimum(dt, gap_max)
    return list(zip(t, dt, labels))


# ---------------------------------------------------------------------------
# 6. Linha do tempo multicâmara: o que cada câmara viu, o consenso e a realidade
# ---------------------------------------------------------------------------
def fig_timeline(df, classes, out_dir, gt_col="GLOBAL_STATUS", events=None):
    """
    Uma figura por run: realidade, o que cada câmara previu e a decisão do consenso, no mesmo eixo.
    - Realidade: segmentos do registo de eventos (GT humano/sintético) se existirem; senão gt_col.
    - Câmaras e consenso: cada predição/decisão vale até à seguinte (o sistema decide 1x por janela).
    """
    paths = []
    for run_id, sub in df.groupby("run_id"):
        mode = sub["mode"].iloc[0]
        # relógio do FRAME (ts da deteção): é o mesmo do registo de eventos
        tsec = sub["ts"].astype("int64") / 1e9
        t0 = tsec.min()
        sub = sub.assign(t=tsec - t0, td=tsec - t0)
        devices = sorted(sub["device"].unique())
        # consenso: as decisões de UM nó (o que mais decidiu; em FL é o central)
        decider = sub["saved_by"].value_counts().idxmax() if "saved_by" in sub else None
        dec = sub[sub["saved_by"] == decider] if decider else sub
        dec = dec.drop_duplicates("decision_ts").sort_values("td")
        step = float(dec["td"].diff().median() or 5.0)
        gap = 1.5 * step

        rows = []
        ev = None
        if events is not None and not events.empty:
            tag = next((t for t in events["tag"].unique() if str(run_id).endswith(f"_{t}")), None)
            if tag:
                ev = events[events["tag"] == tag]
                ev = ev[(ev["inicio_ts"] < t0 + sub["t"].max() + gap) & (ev["fim_ts"] > t0 - gap)]
        if ev is not None and len(ev):
            gt_segments = [(a - t0, b - a, lab) for a, b, lab in zip(ev["inicio_ts"], ev["fim_ts"], ev["esperado"])]
        else:
            g = sub.groupby("t")[gt_col].first()
            gt_segments = _segments(g.index.values, g.values, gap)
        rows.append(("Realidade (GT)", gt_segments))
        for d in devices:
            s_ = sub[sub["device"] == d].drop_duplicates("t").sort_values("t")
            rows.append((d, _segments(s_["t"].values, s_["local_pred"].values, gap)))
        rows.append((SERIES_LABEL.get(mode, mode), _segments(dec["td"].values, dec["global_pred"].values, gap)))

        fig, ax = plt.subplots(figsize=(COL2, 0.28 * len(rows) + 0.75))
        n = len(rows)
        for k, (name, segs) in enumerate(rows):
            y = n - 1 - k
            for start, dur, lab in segs:
                h = 0.64 if lab == "SAFE" else 0.76
                ax.broken_barh([(start, dur)], (y - h / 2, h), lw=0,
                               color=_class_color(lab, classes.index(lab) if lab in classes else 0))
        # erros do consenso face à realidade
        def gt_at(t):
            for a, d_, lab in gt_segments:
                if a <= t < a + d_:
                    return lab
            return "SAFE"
        wrong = [t for t, p in zip(dec["td"], dec["global_pred"]) if p != gt_at(t)]
        ax.scatter(wrong, [-0.62] * len(wrong), marker="|", s=18, color=COLORS["bad"], lw=0.9)
        for yline in (n - 1.5, 0.5):
            ax.axhline(yline, color="#BBBBBB", lw=0.6, ls=(0, (1, 2)))
        labels = [r[0] for r in rows]
        ax.set_yticks(range(n)[::-1], labels)
        for tick, lab in zip(ax.get_yticklabels(), labels):
            if lab == labels[-1]:
                tick.set_color(COLORS.get(mode, INK)); tick.set_fontweight("bold")
            elif lab == labels[0]:
                tick.set_fontweight("bold")
        ax.set_ylim(-0.9, n - 0.4)
        ax.set_xlim(0, max(sub["td"].max(), sub["t"].max()) + gap)
        ax.set_xlabel(f"Tempo desde o início do run (s) · o consenso decide ~de {step:.0f} em {step:.0f} s")
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        seen = {lab for _, segs in rows for _, _, lab in segs}
        present = [c for c in classes if c in seen]
        handles = [plt.Rectangle((0, 0), 1, 1, color=_class_color(c, classes.index(c))) for c in present]
        handles.append(plt.Line2D([], [], marker="|", ls="", color=COLORS["bad"], ms=6))
        ax.legend(handles, _short(present) + ["erro do consenso"], ncol=len(handles), loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=1.2)
        paths.append(_save(fig, out_dir, f"fig6_timeline_{run_id.replace('/', '_')}"))
    return paths


# ---------------------------------------------------------------------------
# 7. Fluxo realidade -> câmara isolada -> consenso (diagrama aluvial)
# ---------------------------------------------------------------------------
def _ribbon(ax, x0, x1, y0a, y0b, y1a, y1b, color, alpha):
    """Fita em S (curva suave) entre [y0a, y0b] em x0 e [y1a, y1b] em x1."""
    xs = np.linspace(x0, x1, 50)
    s = (1 - np.cos(np.linspace(0, np.pi, 50))) / 2
    ax.fill_between(xs, y0a + (y1a - y0a) * s, y0b + (y1b - y0b) * s, color=color, alpha=alpha, lw=0)


def fig_flow(df, classes, out_dir):
    """
    Amostras em que houve perigo (no GT ou em alguma predição): de onde vêm (GT), o que a câmara
    isolada disse e o que o consenso decidiu. Fitas coloridas pela classe real; as que acabam na
    classe certa ficam opacas, as que acabam erradas ficam ténues.
    """
    paths = []
    for mode in _modes(df):
        sub = df[(df["mode"] == mode)]
        sub = sub[(sub["GLOBAL_STATUS"] != SAFE) | (sub["local_pred"] != SAFE) | (sub["global_pred"] != SAFE)]
        if sub.empty:
            continue
        cols = ["GLOBAL_STATUS", "local_pred", "global_pred"]
        titles = ["Realidade", "Câmara isolada", SERIES_LABEL[mode]]
        present = [c for c in classes if c in set(sub[cols].values.ravel())]
        total, pad, w = len(sub), 0.04 * len(sub), 0.06
        xs = [0, 1, 2]

        # posição (topo) de cada classe em cada coluna
        def stack(col):
            counts = sub[col].value_counts()
            pos, y = {}, total + pad * (len(present) - 1)
            for c in present:
                pos[c] = (y, counts.get(c, 0))
                y -= counts.get(c, 0) + pad
            return pos
        stacks = [stack(c) for c in cols]

        fig, ax = plt.subplots(figsize=(COL1 * 1.25, 2.4))
        for (ca, cb), xa, xb in ((cols[:2], 0, 1), (cols[1:], 1, 2)):
            ia, ib = cols.index(ca), cols.index(cb)
            out_off = {c: 0 for c in present}
            in_off = {c: 0 for c in present}
            # ordem estável: por classe real, depois origem, depois destino
            flows = sub.groupby(["GLOBAL_STATUS", ca, cb]).size() if ca != "GLOBAL_STATUS" else \
                sub.groupby(["GLOBAL_STATUS", cb]).size()
            for key, v in flows.items():
                gt, a, b = (key if len(key) == 3 else (key[0], key[0], key[1]))
                top_a = stacks[ia][a][0] - out_off[a]
                top_b = stacks[ib][b][0] - in_off[b]
                out_off[a] += v
                in_off[b] += v
                correct = b == gt
                _ribbon(ax, xa + w / 2, xb - w / 2, top_a, top_a - v, top_b, top_b - v,
                        _class_color(gt, classes.index(gt)), 0.75 if correct or cb == "local_pred" else 0.22)
        for i, st in enumerate(stacks):
            for c, (top, cnt) in st.items():
                if cnt == 0:
                    continue
                ax.add_patch(plt.Rectangle((xs[i] - w / 2, top - cnt), w, cnt,
                                           color=_class_color(c, classes.index(c)) if c != SAFE else "#BDBDBD", lw=0))
                ha, dx = ("right", -w) if i == 0 else ("left", w)
                ax.text(xs[i] + dx, top - cnt / 2, f"{SHORT_NAMES.get(c, c)} {cnt}", ha=ha, va="center", fontsize=6.5)
        for x, t in zip(xs, titles):
            ax.text(x, total + pad * len(present) + 0.02 * total, t, ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold", color=COLORS[mode] if x == 2 else INK)
        ax.set_xlim(-0.55, 2.55)
        ax.axis("off")
        paths.append(_save(fig, out_dir, f"fig7_flow_{mode}"))
    return paths


# ---------------------------------------------------------------------------
# 8. O GL está a funcionar? Três linhas ao longo do run (GL e FL sobrepostos)
# ---------------------------------------------------------------------------
def _frame_groups(ts, gap=0.5):
    """Agrupa os ts dos vários nós no mesmo frame (diferenças < gap s) -> id do frame."""
    t = np.sort(np.unique(ts))
    ids = np.cumsum(np.r_[0, np.diff(t) > gap])
    return pd.Series(ids, index=t)


def oracle_decisions(df, oracle_fn):
    """
    Decisão de referência por frame: o consenso com as predições de TODOS os nós desse frame
    (o que um servidor ideal, sem perdas nem atrasos, decidiria). oracle_fn({nó: probs}) -> classe.
    Devolve df com a coluna 'frame' e 'ORACLE'.
    """
    df = df.copy()
    t = df["ts"].astype("int64") / 1e9
    df["frame"] = df["run_id"].astype(str) + "#" + t.groupby(df["run_id"]).transform(
        lambda s: s.map(_frame_groups(s.values))).astype(int).astype(str)
    local = df.drop_duplicates(["frame", "device"])
    oracle = local.groupby("frame").apply(
        lambda g: oracle_fn({d: [list(p)] for d, p in zip(g["device"], g["local_probs"])}))
    df["ORACLE"] = df["frame"].map(oracle)
    return df


def fig_gl_health(df, gt_col, out_dir, window_s=30, bin_s=5):
    """
    Uma figura para responder "o GL está a funcionar bem?", com GL e FL no mesmo eixo de tempo
    (runs com o mesmo guião, ex: inferência sintética com o mesmo dataset):
      a) acerto ao longo do tempo: câmara isolada vs consenso GL vs consenso FL
      b) nós que entraram em cada decisão (GL a funcionar = todos os nós, como no FL)
      c) fidelidade ao oráculo: decisão igual à de um servidor ideal com todos os nós
    Fundo sombreado = períodos de perigo na realidade.
    """
    need = {"pred_ts", "n_nodes", "ORACLE", gt_col}
    if not need.issubset(df.columns):
        return None
    d = df[df[gt_col].notna()].copy()
    if d.empty:
        return None
    tsec = d["ts"].astype("int64") / 1e9  # relógio do frame (= registo de eventos)
    d["t"] = tsec - tsec.groupby(d["run_id"]).transform("min")
    d["bin"] = (d["t"] // bin_s) * bin_s
    roll = max(1, int(window_s // bin_s))

    def smooth(s):
        return s.sort_index().rolling(roll, min_periods=1, center=True).mean()

    fig, axes = plt.subplots(3, 1, figsize=(COL2, 3.9), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 0.8, 1.0], "hspace": 0.25})
    # fundo: perigo na realidade (do 1º run; os runs seguem o mesmo guião)
    first = d[d["run_id"] == d["run_id"].iloc[0]].groupby("bin")[gt_col].agg(lambda s: (s != SAFE).mean())
    for ax in axes:
        for b, v in first.items():
            if v > 0.5:
                ax.axvspan(b, b + bin_s, color="#F3E3DA", lw=0, zorder=0)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)

    # a) acerto
    loc = d.drop_duplicates(["run_id", "device", "pred_ts"])
    s = smooth(loc.assign(ok=loc["local_pred"] == loc[gt_col]).groupby("bin")["ok"].mean())
    axes[0].plot(s.index, s.values, color=COLORS["local"], lw=1.2, ls=(0, (3, 1.5)), label="Câmara isolada (média)")
    # FL por baixo (mais grosso), GL por cima: se coincidirem vê-se a linha azul dentro da laranja
    order = [m for m in ("federated", "gossip") if m in _modes(d)]
    width = {"federated": 2.6, "gossip": 1.2}
    for mode in order:
        m = d[d["mode"] == mode]
        dec = m.drop_duplicates(["saved_by", "frame"])
        s = smooth(dec.assign(ok=dec["global_pred"] == dec[gt_col]).groupby("bin")["ok"].mean())
        axes[0].plot(s.index, s.values, color=COLORS[mode], lw=width[mode], label=SERIES_LABEL[mode])
    axes[0].set_ylabel(f"Acerto\n(janela {window_s} s)")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0), handlelength=1.6)

    # b) nós por decisão  c) fidelidade ao oráculo
    n_all = d["device"].nunique()
    for k, mode in enumerate(order):
        dec = d[d["mode"] == mode].drop_duplicates(["saved_by", "frame"])
        s = smooth(dec.groupby("bin")["n_nodes"].mean())
        axes[1].plot(s.index, s.values, color=COLORS[mode], lw=width[mode])
        s = smooth(dec.assign(ok=dec["global_pred"] == dec["ORACLE"]).groupby("bin")["ok"].mean())
        axes[2].plot(s.index, s.values, color=COLORS[mode], lw=width[mode])
        fid = (dec["global_pred"] == dec["ORACLE"]).mean()
        axes[2].annotate(f"{'GL' if mode == 'gossip' else 'FL'} {fid:.0%}", (s.index[-1], s.values[-1]),
                         xytext=(5, -7 + 14 * k), textcoords="offset points",
                         color=COLORS[mode], fontsize=7, va="center", fontweight="bold")
    axes[1].set_ylabel("Nós por\ndecisão")
    axes[1].set_ylim(0, n_all + 0.5)
    axes[1].set_yticks(range(0, n_all + 1, max(1, n_all // 5)))
    axes[2].set_ylabel("Igual ao\noráculo")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xlabel("Tempo desde o início do run (s)")
    for ax in (axes[0], axes[2]):
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[2].set_xlim(left=0)
    return _save(fig, out_dir, "fig2_gl_health")
