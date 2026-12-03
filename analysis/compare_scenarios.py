#!/usr/bin/env python3
"""
Compara os algoritmos de agregação ENTRE CENÁRIOS (limpo, ruído, oclusão, falha de nó), em GL e FL,
a partir das table_probas.csv de várias experiências (botão Gerar métricas / make_figures.py).

Convenção de nomes: a etiqueta (--tag do synth_inject) é <cenário>_s<seed>, ex: S1-limpo_s2,
S2-ruido_s2, S3-oclusao_s2, S4-falha_s2. Repetições = seeds diferentes do mesmo cenário.

Avaliação por intervalos de tempo (BIN_S): em cada intervalo conta a decisão do sistema (se houver);
um intervalo SEM decisão (ex: FL depois de o central cair) conta como "sem alarme". Assim a falha
do sistema penaliza a deteção, em vez de desaparecer das métricas.

Uso:
    python3 analysis/compare_scenarios.py experiments/*_S1-limpo* experiments/*_S2-ruido* ... --out experiments/comparacao
Saída: comparacao_algoritmos.csv, figA_algoritmos_cenarios, figB_detecao_vs_falsos_alarmes,
       figC_disponibilidade (cenários com "falha" no nome)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import paper_style, _save, COL2, COLORS, INK, plt  # noqa: E402
from metrics import classification_metrics, SAFE  # noqa: E402

BIN_S = 5.0  # >= 2x a cadência das decisões (~2.5 s): um intervalo vazio é mesmo falta de decisão
CLASSES = ["SAFE", "QUEDA", "SINAL_SOS", "BRACO_ESTENDIDO"]
# ordem e nomes no artigo; o algoritmo proposto fica destacado
ALG_LABELS = {
    "regras_ponderadas_temporal": "Proposto: regras pond. + temporal",
    "regras_ponderadas": "Regras ponderadas",
    "regras": "Regras (k-de-n, OR)",
    "regras_ultimo_frame": "Regras, último frame",
    "fallback_ponderado": "Fallback ponderado",
    "media_ponderada": "Média ponderada",
    "noisy_or": "Noisy-OR",
    "fallback": "Fallback",
    "media": "Média",
    "log_pool": "Log-pool",
}
PROPOSED = "regras_ponderadas_temporal"
MODE_SHORT = {"gossip": "GL", "federated": "FL"}


def column(cen, mode):
    """Coluna/painel nas figuras: sem falha GL e FL decidem igual -> 1 coluna (média dos dois);
    nos cenários de falha separa-se GL e FL. Nome curto: 'S2-ruido' -> 'Ruido'."""
    name = cen.split("-", 1)[-1].replace("-", " ").capitalize().replace("Ruido", "Ruído").replace("Oclusao", "Oclusão")
    name = name.replace("Falha central", "Falha\ncentral").replace("Falha nos", "Falha\nnós")
    return f"{name}\n{MODE_SHORT[mode]}" if "falha" in cen else name


def parse_tag(run):
    tag = "_".join(str(run).split("_")[3:])
    m = re.match(r"(.+)_s(\d+)$", tag)
    return (m.group(1), int(m.group(2))) if m else (tag, 0)


def worst(labels):
    present = set(labels)
    for c in CLASSES[1:]:
        if c in present:
            return c
    return SAFE


def load(exp_dirs):
    frames = []
    for d in exp_dirs:
        f = Path(d) / "classification_performance" / "table_probas.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
        else:
            print(f"⚠️  sem {f}")
    if not frames:
        sys.exit("❌ Nenhuma table_probas.csv encontrada.")
    t = pd.concat(frames, ignore_index=True)
    t[["cenario", "seed"]] = t["run"].apply(lambda r: pd.Series(parse_tag(r)))
    return t


def binned(t):
    """Uma linha por (cenário, seed, modo, alg, intervalo): GT e decisão do sistema nesse intervalo."""
    t = t.assign(bin=(t["t"] // BIN_S).astype(int))
    # GT do cenário/seed: o mesmo dataset nos dois modos -> junta os dois (o GL cobre o run todo)
    gt = t.groupby(["cenario", "seed", "bin"])["GT"].agg(worst)
    rows = []
    for (cen, seed, mode, alg), sub in t.groupby(["cenario", "seed", "mode", "alg"]):
        # decisão MAIS RECENTE do intervalo (em GL há várias, uma por nó: não se faz maioria entre elas,
        # porque o sistema não a faz — cada nó decide; a mais recente é a que está em vigor)
        pred = sub.sort_values("t").groupby("bin")["classe_escolhida"].last()
        g = gt.loc[(cen, seed)]
        rows.append(pd.DataFrame({"cenario": cen, "seed": seed, "mode": mode, "alg": alg, "bin": g.index,
                                  "GT": g.values, "pred": pred.reindex(g.index).fillna("SEM_DECISAO").values}))
    return pd.concat(rows, ignore_index=True)


TOL_S = 3.0  # tolerância nas fronteiras dos eventos (s)


def gt_events(t):
    """Eventos de perigo reais por (cenário, seed): segmentos contínuos da mesma classe no GT das rondas
    (os dois modos juntos: o GL cobre o run inteiro). Devolve {(cen, seed): [(início, fim, classe)]}."""
    events = {}
    for (cen, seed), sub in t.groupby(["cenario", "seed"]):
        g = sub.assign(sec=sub["t"].round(0)).groupby("sec")["GT"].agg(worst).sort_index()
        segs, cur = [], None
        for sec, c in g.items():
            if cur and c == cur[2] and sec - cur[1] <= TOL_S:
                cur[1] = sec
            else:
                if cur and cur[2] != SAFE:
                    segs.append(tuple(cur))
                cur = [sec, sec, c]
        if cur and cur[2] != SAFE:
            segs.append(tuple(cur))
        events[(cen, seed)] = [(a, b + 1, c) for a, b, c in segs]
    return events


def scores(t):
    """
    Métricas POR EVENTO (o que interessa num sistema de alarmes), por (cenário, seed, modo, algoritmo):
      eventos_detetados  fração dos perigos reais com pelo menos 1 alarme da classe certa durante o evento
      tempo_deteccao_s   tempo médio do início do evento até ao 1º alarme certo (eventos detetados)
      falsos_alarmes_min episódios de alarme (rondas seguidas) sem perigo real dessa classe, por minuto
      disponibilidade    fração do tempo do run com decisões (a falha do central em FL aparece aqui)
    Em GL cada nó é um ponto de alarme: conta o alarme de QUALQUER nó (deteção e falsos alarmes).
    """
    events = gt_events(t)
    dur = t.groupby(["cenario", "seed"])["t"].max()
    out = []
    for (cen, seed, mode, alg), sub in t.groupby(["cenario", "seed", "mode", "alg"]):
        ev = events.get((cen, seed), [])
        alarms = sub[sub["classe_escolhida"] != SAFE].sort_values("t")
        det, delays = 0, []
        for a, b, c in ev:
            hit = alarms[(alarms["classe_escolhida"] == c) & (alarms["t"] >= a - TOL_S) & (alarms["t"] <= b + TOL_S)]
            if len(hit):
                det += 1
                delays.append(max(0.0, hit["t"].min() - a))
        # falsos alarmes: alarmes que não caem (com tolerância) num evento real da mesma classe
        false = [tt for tt, c in zip(alarms["t"], alarms["classe_escolhida"])
                 if not any(c == ec and a - TOL_S <= tt <= b + TOL_S for a, b, ec in ev)]
        episodes = sum(1 for i, tt in enumerate(false) if i == 0 or tt - false[i - 1] > 2 * TOL_S)
        T = float(dur.loc[(cen, seed)])
        covered = sub["t"].round(0).nunique()
        step = sub.drop_duplicates("t")["t"].sort_values().diff().median() or 2.5
        out.append({"cenario": cen, "seed": seed, "mode": mode, "alg": alg,
                    "eventos_detetados": det / len(ev) if ev else np.nan,
                    "tempo_deteccao_s": float(np.mean(delays)) if delays else np.nan,
                    "falsos_alarmes_min": episodes / (T / 60) if T else np.nan,
                    "disponibilidade": min(1.0, sub["t"].max() / T) if T else np.nan})
    return pd.DataFrame(out)


def fig_heatmap(sc, out):
    """Algoritmos (linhas) x cenário·modo (colunas): F1, deteção e falsos alarmes; o melhor de cada coluna a negrito."""
    sc = sc.assign(col=[column(c, m) for c, m in zip(sc["cenario"], sc["mode"])])
    order = {column(c, m): (c, m != "gossip") for c, m in zip(sc["cenario"], sc["mode"])}
    mean = sc.groupby(["alg", "col"])[["eventos_detetados", "tempo_deteccao_s", "falsos_alarmes_min"]].mean().reset_index()
    cols = sorted(mean["col"].unique(), key=order.get)
    algs = [a for a in ALG_LABELS if a in set(mean["alg"])]
    panels = [("eventos_detetados", "Eventos detetados", "Blues", True, (0, 1), "{:.0%}"),
              ("tempo_deteccao_s", "Tempo até deteção (s)", "Purples", False, (0, 8), "{:.1f}"),
              ("falsos_alarmes_min", "Falsos alarmes / min", "Reds", False, (0, 3), "{:.1f}")]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 0.24 * len(algs) + 1.1), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, (metric, title, cmap, higher, (vmin, vmax), fmt) in zip(axes, panels):
        M = mean.pivot(index="alg", columns="col", values=metric).reindex(index=algs, columns=cols)
        ax.imshow(M.values, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        best = M.max() if higher else M.min()
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                if np.isnan(v):
                    continue
                strong = v > vmin + 0.6 * (vmax - vmin)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6,
                        color="white" if strong else INK,
                        fontweight="bold" if np.isclose(v, best.iloc[j]) else "normal")
        ax.set_xticks(range(len(cols)), cols, fontsize=6.5)
        ax.set_title(title + (" ↑" if higher else " ↓"))
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_yticks(range(len(algs)), [ALG_LABELS[a] for a in algs])
    for tick, a in zip(axes[0].get_yticklabels(), algs):
        if a == PROPOSED:
            tick.set_fontweight("bold")
    return _save(fig, out, "figA_algoritmos_cenarios")


def fig_tradeoff(sc, out):
    """Por cenário: deteção (y) vs falsos alarmes (x); cada ponto é um algoritmo (média GL+FL e seeds)."""
    sc = sc.assign(col=[column(c, m) for c, m in zip(sc["cenario"], sc["mode"])])
    order = {column(c, m): (c, m != "gossip") for c, m in zip(sc["cenario"], sc["mode"])}
    sc = sc.rename(columns={"eventos_detetados": "detecao", "falsos_alarmes_min": "falsos_alarmes"})
    mean = sc.groupby(["col", "alg"])[["detecao", "falsos_alarmes"]].mean().reset_index()
    cens = sorted(mean["col"].unique(), key=order.get)
    labelled = {PROPOSED: (5, -9), "regras": (5, 3), "fallback": (5, -3)}
    fig, axes = plt.subplots(1, len(cens), figsize=(COL2, 2.0), sharey=True, squeeze=False)
    for ax, cen in zip(axes[0], cens):
        m = mean[mean["col"] == cen]
        for _, r in m.iterrows():
            prop = r["alg"] == PROPOSED
            ax.scatter(r["falsos_alarmes"], r["detecao"], s=40 if prop else 16, zorder=3,
                       color=COLORS["gossip"] if prop else "#9A9A9A", edgecolor="white", lw=0.5)
            if r["alg"] in labelled:
                short = {"regras": "Regras (OR)", "fallback": "Fallback", PROPOSED: "Proposto"}[r["alg"]]
                ax.annotate(short, (r["falsos_alarmes"], r["detecao"]),
                            xytext=labelled[r["alg"]], textcoords="offset points", fontsize=5.5,
                            color=COLORS["gossip"] if prop else INK, fontweight="bold" if prop else "normal")
        ax.set_title(cen.replace("\n", " · "))
        ax.set_xlabel("Falsos alarmes / min")
        ax.set_xlim(-0.1, max(1.0, m["falsos_alarmes"].max() * 1.35))
        ax.set_ylim(0, 1.02)
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("Eventos detetados")
    return _save(fig, out, "figB_detecao_vs_falsos_alarmes")


def fig_availability(b, out):
    """Cenários de falha: % de intervalos com decisão ao longo do tempo, um painel por cenário, GL vs FL."""
    fail = b[b["cenario"].str.contains("falha") & (b["alg"] == PROPOSED)]
    if fail.empty:
        return None
    cens = sorted(fail["cenario"].unique())
    fig, axes = plt.subplots(1, len(cens), figsize=(COL2 / 2 * len(cens), 1.8), sharey=True, squeeze=False)
    for ax, cen in zip(axes[0], cens):
        for mode in ("federated", "gossip"):
            s = fail[(fail["cenario"] == cen) & (fail["mode"] == mode)]
            if s.empty:
                continue
            avail = (s["pred"] != "SEM_DECISAO").groupby(s["bin"]).mean().rolling(4, min_periods=1).mean()
            ax.plot(avail.index * BIN_S, avail.values, color=COLORS[mode],
                    lw=2.2 if mode == "federated" else 1.4, label=MODE_SHORT[mode])
        ax.set_title(cen.split("-", 1)[-1].replace("-", " ").capitalize())
        ax.set_xlabel("Tempo (s)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, axis="y")
    axes[0][0].set_ylabel("Intervalos com decisão")
    axes[0][0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0][0].legend(loc="lower left")
    return _save(fig, out, "figC_disponibilidade")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="+", help="pastas experiments/<data>_<nome> (com classification_performance/)")
    ap.add_argument("--out", default="experiments/comparacao")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t = load(args.experiments)
    b = binned(t)
    sc = scores(t)
    sc.to_csv(out / "comparacao_algoritmos.csv", index=False)
    summary = sc.groupby(["cenario", "mode", "alg"])[["eventos_detetados", "tempo_deteccao_s", "falsos_alarmes_min", "disponibilidade"]] \
                .mean().round(3).reset_index()
    print(summary.to_string(index=False))
    paper_style()
    for p in filter(None, [fig_heatmap(sc, out), fig_tradeoff(sc, out), fig_availability(b, out)]):
        print(f"📊 {p}")


if __name__ == "__main__":
    main()
