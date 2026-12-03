#!/usr/bin/env python3
"""
Gera as figuras e tabelas do artigo a partir de uma ou mais pastas experiments/...
Modo de uso: docs/analysis.md
"""
import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                        # labeling.labeling_utils
sys.path.insert(0, str(ROOT / "aggregation_layer"))  # aggregation_algs (mesmo código dos Pis)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aggregation_algs.algs import aggregate_avg, rules_aggregation
from experiment import load_experiments, recompute_consensus, load_event_logs, attach_human_gt
from figures import paper_style, fig_latency, run_metrics, fig_timeline, fig_gl_health, oracle_decisions
from metrics import classification_metrics, mcnemar, mean_ci
from table_probas import build_table_probas, synth_det_quality

SERIES_METRICS = ["macro_f1", "balanced_accuracy", "mcc", "danger_recall", "false_alarm_rate", "accuracy"]


def class_list(rules, df):
    if rules:
        return ["SAFE"] + [r["label"] for r in sorted(rules["regras"], key=lambda r: r["prioridade"])]
    return sorted(set(df["GLOBAL_STATUS"]) | set(df["local_pred"]) | set(df["global_pred"]))


def per_run_series(df, classes, gt_col="GLOBAL_STATUS"):
    """1 linha por (run, série): série = local | gossip | federated."""
    local = run_metrics(df, classes, "local_pred", gt_col).assign(series="local")
    consensus = run_metrics(df, classes, "global_pred", gt_col)
    consensus["series"] = consensus["mode"]
    return pd.concat([local, consensus], ignore_index=True)


def _fmt(mean, half, digits=3):
    """'0.823' com < 3 runs (sem IC); '0.823 ± 0.041' com >= 3."""
    return f"{mean:.{digits}f}" if pd.isna(half) else f"{mean:.{digits}f} ± {half:.{digits}f}"


def summary_table(per_run):
    """Média (± IC 95% se >= 3 runs) por modo e série. O local é o dos MESMOS runs do modo."""
    rows = []
    for (mode, series), sub in per_run.groupby(["mode", "series"], sort=False):
        row = {"mode": mode, "series": "local" if series == "local" else "consenso",
               "runs": sub["run_id"].nunique()}
        for m in SERIES_METRICS:
            row[m] = _fmt(*mean_ci(sub[m]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["mode", "series"], ascending=[False, False])


COMPACT = {"macro_f1": "Macro-F1", "mcc": "MCC", "danger_recall": "Deteção de perigos",
           "false_alarm_rate": "Falsos alarmes"}


def compact_table(per_run):
    """
    Tabela curta Local vs GL vs FL (para a UI / texto do artigo). Cada consenso aparece junto do
    local DOS MESMOS runs (comparação emparelhada); entre parênteses, o ganho face a esse local.
    """
    rows = []
    for mode, name in (("gossip", "GL"), ("federated", "FL")):
        sub = per_run[per_run["mode"] == mode]
        if sub.empty:
            continue
        cons, loc = sub[sub.series == mode].set_index("run_id"), sub[sub.series == "local"].set_index("run_id")
        rows.append({"": f"Local (runs {name})", "runs": len(loc),
                     **{lab: f"{loc[m].mean():.2f}" for m, lab in COMPACT.items()}})
        rows.append({"": f"Consenso {name}", "runs": len(cons),
                     **{lab: f"{cons[m].mean():.2f} ({(cons[m] - loc[m]).mean():+.2f})" for m, lab in COMPACT.items()}})
    return pd.DataFrame(rows)


def method_comparison(df, classes, rules):
    """Recalcula offline vários métodos de consenso sobre as mesmas probabilidades."""
    df = df[df["round_probs"].notna()]  # só linhas com as probabilidades de todos os nós
    if df.empty:
        return None
    label_map = {c: i for i, c in enumerate(classes)}
    methods = {"local": None, "avg": (aggregate_avg, {})}
    for k in (1, 2, 3):
        r = copy.deepcopy(rules)
        r["min_nos_default"] = k
        for rule in r["regras"]:
            rule.pop("min_nos", None)
        methods[f"rules k={k}"] = (rules_aggregation, dict(rules_config=r, label_map=label_map, verbose=False))
    methods["rules (config)"] = (rules_aggregation, dict(rules_config=rules, label_map=label_map, verbose=False))

    rows = []
    for name, spec in methods.items():
        pred = df["local_pred"] if spec is None else recompute_consensus(df, spec[0], classes, **spec[1])
        for run_id, idx in df.groupby("run_id").groups.items():
            m = classification_metrics(df.loc[idx, "GLOBAL_STATUS"], pred.loc[idx], classes)
            rows.append({"method": name, "run_id": run_id, **m})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="+", help="pastas experiments/<data>_<nome>")
    parser.add_argument("--out", help="pasta de saída (default: <1ª experiência>/figures)")
    parser.add_argument("--run-filter", help="só runs cujo run_id contém este texto (ex: cenarioA)")
    parser.add_argument("--include-legacy", action="store_true",
                        help="incluir linhas antigas sem run_id (gravadas antes do aggregation atual)")
    parser.add_argument("--events", nargs="*",
                        help="registos do tools/event_logger.py (default: experiments/event_logs/*.csv)")
    parser.add_argument("--synth", help="pasta do dataset sintético usado (experiments/synth/...): "
                        "ativa os algoritmos ponderados pela confiança da deteção na table_probas")
    args = parser.parse_args()

    df, rules, report = load_experiments(args.experiments)
    print("\n".join(report))
    if df.empty:
        sys.exit("❌ Sem dados com ground truth.")
    if not args.include_legacy:
        legacy = (df["run_id"] == "sem_run_id").sum()
        if legacy:
            print(f"(ignoradas {legacy} linhas antigas sem run_id; usar --include-legacy para as incluir)")
        df = df[df["run_id"] != "sem_run_id"]
    if args.run_filter:
        df = df[df["run_id"].str.contains(args.run_filter)]
    if df.empty:
        sys.exit("❌ Sem dados depois dos filtros.")

    out = Path(args.out or Path(args.experiments[0]) / "figures")
    out.mkdir(parents=True, exist_ok=True)
    classes = class_list(rules, df)
    paper_style()

    print(f"\nRuns: {df.groupby(['mode', 'run_id']).size().to_dict()}")

    # --- Tabelas ---
    per_run = per_run_series(df, classes)
    per_run.to_csv(out / "metrics_per_run.csv", index=False)
    summary = summary_table(per_run)
    summary.to_csv(out / "metrics_summary.csv", index=False)
    print("\n" + summary.to_string(index=False))
    compact = compact_table(per_run)
    compact.to_csv(out / "results_table.csv", index=False)
    print("\n" + compact.to_string(index=False))

    tests = []
    for mode, sub in df.groupby("mode"):
        t = mcnemar(sub["GLOBAL_STATUS"], sub["local_pred"], sub["global_pred"])
        tests.append({"mode": mode, "n": len(sub), **t})
    pd.DataFrame(tests).to_csv(out / "mcnemar_local_vs_consensus.csv", index=False)
    print("\nMcNemar local vs consenso:\n" + pd.DataFrame(tests).to_string(index=False))

    # --- Ground truth humano (registo de eventos), se existir para estes runs ---
    event_files = args.events if args.events is not None else sorted((ROOT / "experiments" / "event_logs").glob("*.csv"))
    events = load_event_logs(event_files)
    df = attach_human_gt(df, events)
    human = df[df["HUMAN_GT"].notna()]
    gt_col = "HUMAN_GT" if len(human) > 0.5 * len(df) else "GLOBAL_STATUS"

    # --- table_probas: cada algoritmo de agregação sobre as mesmas rondas ---
    det_q = None
    if args.synth:
        tags = {t for t in df["run_id"].astype(str).str.split("_").str[3:].str.join("_")}
        logs = [f for f in event_files if any(str(f).endswith(f"_{t}.csv") for t in tags)]
        det_q = synth_det_quality(args.synth, logs)
    table, alg_summary = build_table_probas(df, rules, classes, gt_col=gt_col, det_quality=det_q)
    if table is not None:
        table.to_csv(out / "table_probas.csv", index=False)
        alg_summary.to_csv(out / "table_probas_summary.csv", index=False)
        print(f"\n🧮 Algoritmos de agregação (GT: {gt_col}):\n" + alg_summary.to_string(index=False))

    # --- Figuras (poucas, as que respondem a "o GL funciona?") ---
    made = []
    if rules:
        label_map = {c: i for i, c in enumerate(classes)}
        oracle = lambda probs: classes[int(rules_aggregation(probs, rules_config=rules, label_map=label_map,
                                                              verbose=False)[0].argmax())]
        df = oracle_decisions(df, oracle)
        made.append(fig_gl_health(df, gt_col, out))
    made += fig_timeline(df, classes, out, gt_col=gt_col, events=events)
    made.append(fig_latency(df, out))
    if not human.empty:
        print(f"\n👤 Ground truth humano: {len(human)}/{len(df)} predições dentro de segmentos registados")
        per_run_h = per_run_series(human, classes, gt_col="HUMAN_GT")
        per_run_h.to_csv(out / "metrics_per_run_humanGT.csv", index=False)
        summary_h = summary_table(per_run_h)
        summary_h.to_csv(out / "metrics_summary_humanGT.csv", index=False)
        if gt_col == "HUMAN_GT":
            # A tabela principal (e a da UI) passa a ser contra a REALIDADE, não contra as regras
            compact = compact_table(per_run_h)
            compact.to_csv(out / "results_table.csv", index=False)
            print("\n📋 results_table.csv contra o GT humano/sintético:\n" + compact.to_string(index=False))
        print(summary_h.to_string(index=False))
        # Qualidade das próprias regras: GT das regras vs o que aconteceu
        rules_q = classification_metrics(human["HUMAN_GT"], human["GLOBAL_STATUS"], classes)
        pd.DataFrame([rules_q]).to_csv(out / "rules_vs_humanGT.csv", index=False)
        print(f"\n📏 Regras vs realidade (GT das regras contra GT humano): "
              f"macro-F1 {rules_q['macro_f1']:.3f}, accuracy {rules_q['accuracy']:.3f}")
    else:
        print("\n👤 Sem registo de eventos para estes runs (tools/event_logger.py).")

    print("\n📊 Figuras:")
    for p in filter(None, made):
        print(f"   {p}")


if __name__ == "__main__":
    main()
