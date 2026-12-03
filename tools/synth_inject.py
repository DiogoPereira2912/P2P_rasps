#!/usr/bin/env python3
"""
Injeta um dataset sintético (tools/synth_detections.py) nos Raspberries, no lugar da câmara,
para correr a fase de RECOLHA (COLLECTION) do sistema real com esses dados:
labeler -> regras -> troca entre nós -> merge -> local_output_<nó>. Depois é só TREINAR na UI.

Passos que o script faz:
  1. para o detetor (docker stop detector_container) em cada nó, para não misturar frames reais;
  2. envia o comando COLLECTION a todos os nós com max_saves = nº de frames do dataset;
  3. publica cada frame em internal/raw_detections do broker de cada nó (igual ao detetor),
     com os timestamps deslocados para "agora" (mantendo o alinhamento entre nós);
  4. grava o ground truth (events.csv deslocado) em experiments/event_logs/;
  5. volta a arrancar o detetor (fica parado à espera de comandos).

Corre DENTRO do contentor da UI (tem paho-mqtt, as chaves SSH e o repo em /repo):
  python3 tools/synth_detections.py docs/cenarios/treino_v2.csv --out experiments/synth/treino --seed 1 --reps 2 --all-cams
  docker exec -it streamlit_control_center python3 /repo/tools/synth_inject.py /repo/experiments/synth/treino --tag synth_treino
  (inferência: --phase INFERENCE --mode GL   ou   --phase INFERENCE --mode FL --central-ip 192.168.0.110)

Antes: apagar data_exports/ nos Pis (recolha nova) e ter os serviços a correr.
"""
import argparse
import subprocess
import threading
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "control" / "streamlit"))
from mqtt_com import Processor  # noqa: E402

SSH_OPTS = ["-F", "/dev/null", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"]


def ssh(user, ip, cmd):
    r = subprocess.run(["ssh", *SSH_OPTS, f"{user}@{ip}", cmd], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def frames_of(df):
    """Lista de frames (cada frame = lista de deteções com o mesmo ts), por ordem."""
    df = df.sort_values("ts")
    out = []
    for _, g in df.groupby("ts", sort=True):
        rows = []
        for r in g.to_dict("records"):
            r["keypoints"] = [[float(v) for v in kp] for kp in r["keypoints"]]
            r["confidence"] = float(r["confidence"])
            for c in ("box_x1", "box_y1", "box_x2", "box_y2", "roi_id"):
                r[c] = int(r[c])
            rows.append(r)
        out.append(rows)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("synth_dir", help="pasta gerada pelo synth_detections.py")
    ap.add_argument("--tag", required=True, help="nome do registo de eventos (ex: synth_treino)")
    ap.add_argument("--phase", choices=["COLLECTION", "INFERENCE"], default="COLLECTION")
    ap.add_argument("--mode", choices=["GL", "FL"], default="GL", help="só INFERENCE")
    ap.add_argument("--central-ip", help="só INFERENCE em FL: IP do servidor central")
    ap.add_argument("--rate", type=float, help="frames/s enviados a cada nó "
                    "(por defeito 20 na recolha; 1 na inferência = tempo real, o consenso usa janelas de 5 s)")
    ap.add_argument("--keep-detector", action="store_true", help="não parar o detetor")
    ap.add_argument("--fail-node", help="nó(s) que FALHAM a meio, ex: rasp1 (= central em FL) ou rasp2,rasp3: "
                    "pára o pipeline e o aggregation (o labeler continua, para o ground truth fechar). "
                    "Voltam a arrancar no fim")
    ap.add_argument("--fail-at", type=float, default=120, help="segundos após o início em que o nó falha")
    args = ap.parse_args()
    fail_nodes = [n for n in (args.fail_node or "").split(",") if n]
    if args.rate is None:
        args.rate = 20 if args.phase == "COLLECTION" else 1
    if args.phase == "INFERENCE" and args.mode == "FL" and not args.central_ip:
        sys.exit("❌ FL precisa de --central-ip")

    inv = yaml.safe_load(open(ROOT / "inventory.yaml"))
    port = inv["defaults"]["mosquitto_port"]
    user = inv["ssh_user"]
    nodes = {name: n["ip"] for name, n in inv["nodes"].items()}
    synth = Path(args.synth_dir)

    data = {}
    for name in nodes:
        f = synth / name / f"raw_{name}.parquet"
        if not f.exists():
            sys.exit(f"❌ Falta {f} (o dataset tem de ter os nós do inventory.yaml)")
        data[name] = pd.read_parquet(f)
    t_min = min(d["ts"].min() for d in data.values())
    offset = time.time() + 15 - t_min  # 1º frame daqui a ~15 s
    frames = {}
    for name, d in data.items():
        d = d.copy()
        d["ts"] = d["ts"] + offset
        frames[name] = frames_of(d)
    n = min(len(f) for f in frames.values())
    print(f"📦 {synth}: {n} frames por nó -> max_saves = {n}")

    if not args.keep_detector:
        for name, ip in nodes.items():
            ok, msg = ssh(user, ip, "docker stop detector_container")
            print(f"  ⏸  detetor {name}: {'parado' if ok else 'ERRO ' + msg[-120:]}")

    clients = {name: Processor(raspberry_id=f"synth_{name}_{int(time.time())}", broker=ip, port=port,
                               base_topic="", qos=1) for name, ip in nodes.items()}
    try:
        if args.phase == "COLLECTION":
            cfg = {"save_interval": 1, "max_saves": n}
        else:
            run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{args.mode}_{args.tag}"
            cfg = {"mode": args.mode, "max_saves": n, "run_id": run_id}
            if args.central_ip:
                cfg["central_ip"] = args.central_ip
            print(f"🏷️ run_id: {run_id}")
        for name, c in clients.items():
            c.publish({"command": args.phase, "config": cfg}, topic="system/control/")
        print(f"🔴 {args.phase} enviado a todos os nós. A aguardar 5 s...")
        time.sleep(5)

        t0 = time.time()
        fail_ts = None
        for i in range(n):
            if fail_nodes and fail_ts is None and i >= args.fail_at * args.rate:
                fail_ts = frames[fail_nodes[0]][i][0]["ts"]
                for fn in fail_nodes:
                    threading.Thread(target=ssh, args=(user, nodes[fn], "docker stop pipeline aggregation"),
                                     daemon=True).start()
                print(f"  💥 FALHA: {', '.join(fail_nodes)} (pipeline + aggregation parados) aos {i / args.rate:.0f} s")
            for name, c in clients.items():
                c.publish(frames[name][i], topic="internal/raw_detections")
            time.sleep(1 / args.rate)
            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f"  📤 {i + 1}/{n} frames ({time.time() - t0:.0f} s)")
        time.sleep(2)
    finally:
        for c in clients.values():
            c.disconnect()

    # Ground truth com os mesmos instantes que os dados enviados
    ev = pd.read_csv(synth / "events.csv")
    for col in ("inicio_ts", "fim_ts"):
        ev[col] = ev[col] + offset
    ev["inicio"] = ev["inicio_ts"].map(lambda t: datetime.fromtimestamp(t).strftime("%H:%M:%S"))
    ev["fim"] = ev["fim_ts"].map(lambda t: datetime.fromtimestamp(t).strftime("%H:%M:%S"))
    ev["tag"] = args.tag
    if fail_nodes and fail_ts:
        ev = pd.concat([ev, pd.DataFrame([{"tag": args.tag, "acao": "NOTA", "inicio_ts": fail_ts, "fim_ts": fail_ts,
                                           "nota": f"falha {','.join(fail_nodes)}"}])], ignore_index=True)
    out = ROOT / "experiments" / "event_logs" / f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out, index=False)
    print(f"📝 Ground truth: {out.relative_to(ROOT)}")

    for fn in fail_nodes:
        ok, msg = ssh(user, nodes[fn], "docker start pipeline aggregation")
        print(f"  🔁 {fn}: pipeline + aggregation {'arrancados' if ok else 'ERRO ' + msg[-120:]}")
    if not args.keep_detector:
        for name, ip in nodes.items():
            ok, msg = ssh(user, ip, "docker start detector_container")
            print(f"  ▶️  detetor {name}: {'arrancado' if ok else 'ERRO ' + msg[-120:]}")

    if args.phase == "COLLECTION":
        print("\n✅ Enviado. Nos logs do labeler deve aparecer 'RECOLHA TERMINADA' e depois o merge.")
        print("   A seguir: TREINAR na UI (tab de treino), como numa recolha normal.")
    else:
        print("\n✅ Enviado. Esperar 'MERGE INFERENCIA GRAVADO' nos labelers e gerar as métricas na UI.")


if __name__ == "__main__":
    main()
