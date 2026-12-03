"""
table_probas: para CADA ronda de consenso e CADA algoritmo de agregação, o vetor de
probabilidades que o algoritmo dá, a classe que escolhe e o ground truth — todos sobre
exatamente as mesmas predições dos nós (coluna round_probs gravada pelo aggregation).
Serve para ver se o algoritmo em si faz diferença.

Saídas (em classification_performance/, geradas pelo make_figures.py):
  table_probas.csv          | mode | run | ronda | t | alg | probas | classe_escolhida | GT |  (t = s desde o início do run)
  table_probas_summary.csv  métricas por (modo, algoritmo) contra o GT
"""
import json

import numpy as np
import pandas as pd

from aggregation_algs.algs import ALGS_DICT, pool_frames, danger_evidence, weighted_rules_aggregation
from metrics import classification_metrics, SAFE


def _frames(v):
    """round_probs antigo: {nó: [p...]} (1 frame); novo: {nó: [[p...], ...]} (todos os frames)."""
    arr = np.asarray(v, dtype=float)
    return np.atleast_2d(arr)


def _worst(labels, classes):
    """Estado de uma ronda: o perigo de maior prioridade presente (ordem de classes), senão SAFE."""
    present = set(labels.dropna())
    for c in classes[1:]:
        if c in present:
            return c
    return SAFE if present else None


def detection_quality(conf, keypoints):
    """Qualidade de UMA deteção: confiança da caixa x confiança média dos keypoints (0 se não há pessoa)."""
    if conf is None or conf <= 0:
        return 0.0
    k = np.array([list(p) for p in keypoints], dtype=float)
    kc = k[:, 2] if k.ndim == 2 and k.shape[1] >= 3 else np.array([0.0])
    return float(conf * np.clip(kc, 0, 1).mean())


def synth_det_quality(synth_dir, event_logs):
    """
    Pesos para dados SINTÉTICOS: lê as deteções originais (tools/synth_detections.py) e desloca os
    ts como o synth_inject fez (offset tirado dos registos de eventos). Devolve f(nó, t0, t1) -> peso
    = melhor qualidade de deteção do nó nesse intervalo.
    """
    from pathlib import Path
    synth_dir = Path(synth_dir)
    base = pd.read_csv(synth_dir / "events.csv")["inicio_ts"].min()
    offsets = [pd.read_csv(f)["inicio_ts"].min() - base for f in event_logs]
    q = {}
    for f in synth_dir.glob("*/raw_*.parquet"):
        d = pd.read_parquet(f)
        qual = [detection_quality(c, k) if lt == "person" else 0.0
                for c, k, lt in zip(d["confidence"], d["keypoints"], d["label_type"])]
        q[f.parent.name] = pd.concat([pd.Series(qual, index=d["ts"] + o) for o in offsets]).sort_index()

    def lookup(node, t0, t1):
        s = q.get(node)
        if s is None:
            return 1.0
        v = s.loc[t0:t1]
        return float(v.max()) if len(v) else 0.0
    return lookup


def algorithms(rules, label_map):
    """{nome: função({nó: frames}) -> vetor}. Cada nó entra com todos os frames da janela."""
    def pooled(fn, **kw):
        return lambda nodes: np.asarray(fn({k: [pool_frames(f)] for k, f in nodes.items()}, **kw))[0]

    algs = {
        "regras": pooled(ALGS_DICT["rules"], rules_config=rules, label_map=label_map, verbose=False),
        "media": pooled(ALGS_DICT["avg"]),
        "max": pooled(ALGS_DICT["max"]),
        "noisy_or": pooled(ALGS_DICT["noisy_or"]),
        "log_pool": pooled(ALGS_DICT["log_pool"]),
        # média + "se a margem top1-top2 < 0.3, escolhe a classe de maior prioridade"
        "fallback": pooled(ALGS_DICT["fallback"], threshold=0.3, fallback_mode="priority",
                           priority_map={i: i for i in range(1, len(label_map))}),
        # ponderados pela qualidade da deteção (só se houver pesos: ver build_table_probas)
        "media_ponderada": lambda nodes, w=None: np.asarray(ALGS_DICT["weighted_avg"](
            {k: [pool_frames(f)] for k, f in nodes.items()}, weights=w))[0],
        "fallback_ponderado": lambda nodes, w=None: np.asarray(ALGS_DICT["weighted_fallback"](
            {k: [pool_frames(f)] for k, f in nodes.items()}, weights=w, threshold=0.3,
            priority_map={i: i for i in range(1, len(label_map))}))[0],
        # como era antes: só o último frame de cada nó na janela
        "regras_ultimo_frame": lambda nodes: np.asarray(ALGS_DICT["rules"](
            {k: [f[-1]] for k, f in nodes.items()}, rules_config=rules, label_map=label_map, verbose=False))[0],
    }
    return algs


WEIGHTED = ("media_ponderada", "fallback_ponderado")
# Algoritmos novos (precisam dos pesos; o temporal também da ronda anterior do mesmo decisor)
EVIDENCE = ("regras_ponderadas", "regras_ponderadas_temporal")


def build_table_probas(df, rules, classes, gt_col="HUMAN_GT", det_quality=None):
    """det_quality: f(nó, t0, t1) -> peso; sem ela os algoritmos ponderados ficam de fora."""
    if "round_probs" not in df.columns or not rules:
        return None, None
    label_map = {c: i for i, c in enumerate(classes)}
    algs = algorithms(rules, label_map)
    gt_col = gt_col if gt_col in df.columns and df[gt_col].notna().any() else "GLOBAL_STATUS"

    id2dev = dict(zip(df["node_id"].astype(str), df["device"])) if "node_id" in df.columns else {}
    rows = []
    keys = ["run_id", "saved_by", "decision_ts"] if "saved_by" in df.columns else ["run_id", "decision_ts"]
    # t relativo ao relógio do PRÓPRIO decisor: um Pi com a hora errada não desloca as rondas
    t0 = df.groupby(["run_id", "saved_by"] if "saved_by" in df.columns else ["run_id"])["decision_ts"].transform("min")
    df = df.assign(t=df["decision_ts"] - t0).sort_values(keys)
    prev_ev = {}
    for key, r in df.groupby(keys, sort=False):
        raw = r["round_probs"].iloc[0]
        if not isinstance(raw, str):
            continue
        nodes = {k: _frames(v) for k, v in json.loads(raw).items()}
        base = {
            "run_id": r["run_id"].iloc[0], "mode": r["mode"].iloc[0],
            "decisor": r["saved_by"].iloc[0] if "saved_by" in r else "",
            "t": round(float(r["t"].iloc[0]), 2), "n_nos": len(nodes),
            "n_frames": int(sum(len(f) for f in nodes.values())),
            "gt": _worst(r[gt_col], classes), "gt_regras": _worst(r["GLOBAL_STATUS"], classes),
            "decisao_no_pi": r["global_pred"].iloc[0],
        }
        weights = None
        raw_w = r["round_weights"].iloc[0] if "round_weights" in r else None
        if isinstance(raw_w, str) and raw_w not in ("", "{}"):
            weights = json.loads(raw_w)  # pesos gravados pelo aggregation do Pi
        elif det_quality is not None:
            ft = r["ts"].astype("int64") / 1e9
            weights = {k: det_quality(id2dev.get(k, k), ft.min() - 1.0, ft.max() + 0.5) for k in nodes}
        if weights is not None:
            pooled = {k: [pool_frames(f)] for k, f in nodes.items()}
            ev_now = danger_evidence(pooled, weights, rules.get("prob_threshold", 0.5))
            run_dec = (base["run_id"], base["decisor"])
            ev_temp = np.where(ev_now > 0, ev_now + prev_ev.get(run_dec, 0), 0)  # memória só reforça
            prev_ev[run_dec] = ev_now
            for name, e in zip(EVIDENCE, (ev_now, ev_temp)):
                vec = np.asarray(weighted_rules_aggregation(pooled, weights, rules_config=rules,
                                                            label_map=label_map, evidence=e))[0]
                pred = classes[int(np.argmax(vec))]
                rows.append({**base, "alg": name, **{f"p_{c}": round(float(p), 4) for c, p in zip(classes, vec)},
                             "pred": pred, "acertou": pred == base["gt"]})
        for name, fn in algs.items():
            if name in WEIGHTED:
                if weights is None:
                    continue
                vec = fn(nodes, weights)
            else:
                vec = fn(nodes)
            pred = classes[int(np.argmax(vec))]
            rows.append({**base, "alg": name, **{f"p_{c}": round(float(p), 4) for c, p in zip(classes, vec)},
                         "pred": pred, "acertou": pred == base["gt"]})
    table = pd.DataFrame(rows)
    if table.empty:
        return None, None
    # Versão simples: | mode | run | ronda | t | alg | probas | classe_escolhida | GT |  (t = s desde o início do run)
    # (a ronda permite comparar os algoritmos sobre exatamente as mesmas predições)
    table["ronda"] = table.groupby(["run_id", "decisor", "t"], sort=False).ngroup()
    table["ronda"] -= table.groupby("run_id")["ronda"].transform("min")
    names = [{"SINAL_SOS": "SOS", "BRACO_ESTENDIDO": "BRACO"}.get(c, c) for c in classes]
    table["probas"] = table[[f"p_{c}" for c in classes]].apply(
        lambda r: " | ".join(f"{n} {v:.2f}" for n, v in zip(names, r)), axis=1)
    simple = table.rename(columns={"run_id": "run", "pred": "classe_escolhida", "gt": "GT"})[
        ["mode", "run", "ronda", "t", "alg", "probas", "classe_escolhida", "GT"]]

    summary = []
    for (mode, alg), sub in table.dropna(subset=["gt"]).groupby(["mode", "alg"]):
        m = classification_metrics(sub["gt"], sub["pred"], classes)
        summary.append({"mode": mode, "alg": alg, "rondas": len(sub),
                        **{k: round(m[k], 3) for k in ("accuracy", "macro_f1", "danger_recall", "false_alarm_rate")}})
    summary = pd.DataFrame(summary).sort_values(["mode", "macro_f1"], ascending=[True, False])
    return simple, summary
