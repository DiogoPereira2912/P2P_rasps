#!/usr/bin/env python3
"""
Corre uma CAMPANHA inteira sem intervenção: relógios -> datasets -> (treino) -> runs GL/FL de cada
cenário (espera pelo merge e envia STOP entre runs) -> métricas por cenário -> comparação.

Cenários (dados sintéticos do guião docs/cenarios/cenario_misto.csv, todas as câmaras a ver):
  S1-limpo          tudo limpo
  S2-ruido          rasp4 e rasp5 com deteções falsas (30%)
  S3-oclusao        rasp2 e rasp3 perdem a pessoa (70%)
  S4-falha-central  dados do S1; o rasp1 (central do FL) falha aos 120 s
  S5-falha-nos      dados do S1; o rasp2 e o rasp3 falham aos 120 s

Corre DENTRO do contentor da UI (paho-mqtt, chaves SSH, Grafana/Prometheus na rede interna):
  docker exec -it streamlit_control_center python3 /repo/tools/run_campaign.py --name campanha1 --seeds 3
  ... --seeds 2,3,4 --scenarios S1-limpo,S4-falha-central     # só alguns
  ... --train                                                 # recolha + treino primeiro
  ... --metrics-only                                          # só (re)gerar as métricas dos runs já feitos
  ... --dry-run                                               # mostra o plano sem fazer nada

Resultados (como o botão Gerar métricas da UI, uma pasta por cenário):
    experiments/<data>_<cenário>/   raw_data, classification_performance, hardware_performance
    experiments/<data>_<name>_comparacao/   figA/figB/figC + comparacao_algoritmos.csv
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "control" / "streamlit"))
from mqtt_com import Processor  # noqa: E402

SCRIPT = "docs/cenarios/cenario_misto.csv"
CENTRAL = "rasp1"
SCENARIOS = {
    "S1-limpo": {"data": "S1-limpo", "gen": [], "fail": []},
    "S2-ruido": {"data": "S2-ruido", "gen": ["--noisy-cam", "rasp4,rasp5", "--noise-rate", "0.3"], "fail": []},
    "S3-oclusao": {"data": "S3-oclusao", "gen": ["--occluded-cam", "rasp2,rasp3", "--occlusion-rate", "0.7"],
                   "fail": []},
    "S4-falha-central": {"data": "S1-limpo", "gen": [], "fail": ["--fail-node", CENTRAL, "--fail-at", "120"]},
    "S5-falha-nos": {"data": "S1-limpo", "gen": [], "fail": ["--fail-node", "rasp2,rasp3", "--fail-at", "120"]},
}
SSH_OPTS = ["-F", "/dev/null", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"]
PY = sys.executable

INV = yaml.safe_load(open(ROOT / "inventory.yaml"))
NODES = {n: v["ip"] for n, v in INV["nodes"].items()}
USER, PORT = INV["ssh_user"], INV["defaults"]["mosquitto_port"]
DRY = False


def say(msg):
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, check=True):
    print("   $ " + " ".join(map(str, cmd)), flush=True)
    if DRY:
        return ""
    r = subprocess.run(list(map(str, cmd)), cwd=ROOT, text=True, capture_output=True)
    out = (r.stdout or "") + (r.stderr or "")
    print("\n".join("     " + l for l in out.strip().splitlines()[-6:]), flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"falhou: {' '.join(map(str, cmd))}")
    return out


def ssh(ip, cmd):
    r = subprocess.run(["ssh", *SSH_OPTS, f"{USER}@{ip}", cmd], capture_output=True, text=True)
    return r.stdout.strip()


def log_count(container, text):
    """Nº de vezes que text aparece nos logs do contentor, por nó."""
    return {n: int(ssh(ip, f"docker logs {container} 2>&1 | grep -c '{text}'") or 0) for n, ip in NODES.items()}


def wait_log(container, text, baseline, nodes=None, timeout=240):
    """Espera até o texto aparecer de novo nos logs de todos os nós (ou timeout)."""
    if DRY:
        return
    nodes = nodes or list(NODES)
    t0 = time.time()
    while time.time() - t0 < timeout:
        now = log_count(container, text)
        missing = [n for n in nodes if now[n] <= baseline.get(n, 0)]
        if not missing:
            print(f"   ✅ '{text[:40]}' em todos os nós ({time.time() - t0:.0f} s)", flush=True)
            return
        time.sleep(5)
    print(f"   ⚠️  timeout à espera de '{text[:40]}' em: {', '.join(missing)} (continuo)", flush=True)


def command(cmd):
    print(f"   📡 {cmd} -> todos os nós", flush=True)
    if DRY:
        return
    for ip in NODES.values():
        try:
            p = Processor(raspberry_id=f"campaign_{int(time.time())}", broker=ip, port=PORT, base_topic="", qos=1)
            p.publish({"command": cmd}, topic="system/control/")
            time.sleep(0.3)
            p.disconnect()
        except Exception as e:
            print(f"   ⚠️  {ip}: {e}", flush=True)


def dataset(scen, seed):
    s = SCENARIOS[scen]
    out = ROOT / "experiments" / "synth" / f"s{seed}" / s["data"]
    if not (out / "events.csv").exists() or DRY:
        gen = SCENARIOS[s["data"]]["gen"] if s["data"] in SCENARIOS else []
        run([PY, "tools/synth_detections.py", SCRIPT, "--seed", seed, "--all-cams", "--out", out, *gen])
    return out


def train():
    say("🧠 Recolha + treino")
    treino = ROOT / "experiments" / "synth" / "treino"
    if not (treino / "events.csv").exists():
        run([PY, "tools/synth_detections.py", "docs/cenarios/treino_v2.csv", "--seed", 1, "--reps", 3,
             "--all-cams", "--out", treino])
    base = {} if DRY else log_count("labeler_container", "MERGE GRAVADO COM SUCESSO")
    run([PY, "tools/synth_inject.py", treino, "--tag", "treino"])
    wait_log("labeler_container", "MERGE GRAVADO COM SUCESSO", base)
    base = {} if DRY else log_count("pipeline", "Modelo treinado com sucesso")
    command("TRAIN")
    wait_log("pipeline", "Modelo treinado com sucesso", base, timeout=900)


def one_run(scen, seed, mode):
    data = dataset(scen, seed)
    tag = f"{scen}_s{seed}"
    say(f"▶️  {tag} · {mode}")
    cmd = [PY, "tools/synth_inject.py", data, "--tag", tag, "--phase", "INFERENCE", "--mode", mode]
    if mode == "FL":
        cmd += ["--central-ip", NODES[CENTRAL]]
    cmd += SCENARIOS[scen]["fail"]
    base = {} if DRY else log_count("labeler_container", "MERGE INFERENCIA GRAVADO")
    run(cmd)
    wait_log("labeler_container", "MERGE INFERENCIA GRAVADO", base)
    command("STOP")
    if not DRY:
        time.sleep(10)


def metrics(name, scens, only_seed=None):
    """Igual ao botão Gerar métricas da UI: UMA pasta por cenário, experiments/<data>_<cenário>/
    (raw_data, classification_performance, hardware_performance). A comparação fica em
    experiments/<data>_<name>_comparacao/."""
    dirs = []
    for scen in scens:
        say(f"📊 {scen}: trazer dados dos Pis e gerar métricas")
        out = run(["bash", "tools/fetch_results.sh", scen])
        d = next((l.split("Resultados em:")[-1].strip() for l in out.splitlines() if "Resultados em:" in l),
                 f"experiments/<data>_{scen}")
        # com only_seed só entram os runs dessa seed (ex: ignorar repetições antigas)
        filt = ["--run-filter", f"_{scen}_s{only_seed}" if only_seed else f"_{scen}_s"]
        run([PY, "analysis/make_figures.py", f"{d}/raw_data", "--out", f"{d}/classification_performance"] + filt,
            check=False)
        hw = f"{d}/hardware_performance"
        run([PY, "tools/export_metrics.py", "--since", "7d", "--out", hw] + filt, check=False)
        run([PY, "analysis/system_figures.py", hw, "--out", hw, "--summary-only"], check=False)
        run([PY, "tools/grafana_export.py", "--since", "7d", "--grafana", "http://grafana:3000", "--out", hw] + filt,
            check=False)
        dirs.append(d)
    say("🧮 Comparação entre cenários")
    comp = f"experiments/{time.strftime('%Y-%m-%d_%H%M')}_{name}_comparacao"
    run([PY, "analysis/compare_scenarios.py", *dirs, "--out", comp], check=False)
    say("✅ Pastas: " + ", ".join(dirs + [comp]))


def main():
    global DRY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="nome da campanha (pasta de resultados)")
    ap.add_argument("--seeds", default="2", help="ex: 2 ou 2,3,4 (uma repetição por seed)")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS), help="subconjunto, separado por vírgulas")
    ap.add_argument("--modes", default="GL,FL")
    ap.add_argument("--train", action="store_true", help="fazer recolha + treino antes dos runs")
    ap.add_argument("--no-sync", action="store_true", help="não acertar os relógios dos Pis")
    ap.add_argument("--metrics-only", action="store_true", help="não correr runs, só gerar as métricas")
    ap.add_argument("--dry-run", action="store_true", help="mostrar o plano sem executar")
    ap.add_argument("--only-seeds", action="store_true",
                    help="métricas só com os runs das seeds desta campanha (1 seed), ignorando runs antigos")
    args = ap.parse_args()
    DRY = args.dry_run

    scens = [s for s in args.scenarios.split(",") if s]
    unknown = [s for s in scens if s not in SCENARIOS]
    if unknown:
        sys.exit(f"❌ cenários desconhecidos: {unknown} (opções: {', '.join(SCENARIOS)})")
    seeds = [s for s in args.seeds.split(",") if s]
    modes = [m for m in args.modes.split(",") if m]
    n_runs = len(scens) * len(seeds) * len(modes)
    say(f"Campanha '{args.name}': {len(scens)} cenários × {len(seeds)} seeds × {len(modes)} modos = {n_runs} runs "
        f"(~{n_runs * 6} min)")

    if not args.metrics_only:
        if not args.no_sync:
            say("⏱  Acertar relógios")
            run([PY, "tools/sync_clocks.py"], check=False)
            for ip in NODES.values():  # o cAdvisor pode ter arrancado com a hora errada
                if not DRY:
                    ssh(ip, "docker restart cadvisor")
        if args.train:
            train()
        for seed in seeds:
            for scen in scens:
                for mode in modes:
                    try:
                        one_run(scen, seed, mode)
                    except Exception as e:
                        print(f"   ❌ {scen}_s{seed} {mode}: {e} (sigo para o próximo)", flush=True)
                        command("STOP")
    if args.only_seeds and len(seeds) > 1:
        print("⚠️  --only-seeds só funciona com 1 seed; as métricas incluem todas as seeds", flush=True)
    metrics(args.name, scens, seeds[0] if args.only_seeds and len(seeds) == 1 else None)


if __name__ == "__main__":
    main()
