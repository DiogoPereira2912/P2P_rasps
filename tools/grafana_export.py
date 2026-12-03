#!/usr/bin/env python3
"""
Exporta os painéis do Grafana como PNG, com o intervalo de tempo de cada run (ou dos últimos
minutos). Os dados vêm do Prometheus do Mac, por isso funciona DEPOIS de sair da rede do lab,
desde que o Mac estivesse ligado a ela durante o run.

Precisa do serviço "renderer" (control/compose.yaml). Uma vez, com internet:
    cd control && docker compose pull renderer && docker compose up -d

Autenticação: token de uma service account do Grafana (Administration > Users and access >
Service accounts > Add, papel Viewer > Add token), guardado em inventory.secrets.yaml (fora do git):
    grafana_token: glsa_...
(alternativas: variável GRAFANA_TOKEN, ou --auth utilizador:password)

Uso (no Mac):
    python3 tools/grafana_export.py                          # runs das últimas 24 h
    python3 tools/grafana_export.py --since 3h --run-filter synthA
    python3 tools/grafana_export.py --last 20m               # sem runs: só os últimos 20 min
Saída: experiments/grafana/<run_id>/<dashboard>__<painel>.png
"""
import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from export_metrics import find_runs, parse_duration  # noqa: E402

DASHBOARDS = ROOT / "control" / "grafana" / "dashboards"
PAD_S = 20  # margem antes/depois do run


def slug(text):
    text = text.lower()
    for a, b in (("áàâã", "a"), ("éê", "e"), ("í", "i"), ("óôõ", "o"), ("ú", "u"), ("ç", "c")):
        text = re.sub(f"[{a}]", b, text)
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")[:60]


def panels(all_panels=False):
    """(uid, dashboard, id, título) a exportar. Por defeito só os gráficos com UMA linha por nó
    (legenda "{{node}}": CPU, RAM, rede, temperatura, consenso por nó)."""
    out = []
    for f in sorted(DASHBOARDS.glob("*.json")):
        d = json.load(open(f))
        for p in d.get("panels", []):
            legends = [t.get("legendFormat") for t in p.get("targets", [])]
            per_node = p.get("type") == "timeseries" and legends == ["{{node}}"]
            if per_node or (all_panels and p.get("type") not in ("row", "text")):
                out.append((d["uid"], f.stem, p["id"], p.get("title", str(p["id"]))))
    return out


def auth_header(auth):
    """Bearer com o token (secrets/env) ou Basic com --auth utilizador:password."""
    if auth:
        return "Basic " + base64.b64encode(auth.encode()).decode()
    token = os.getenv("GRAFANA_TOKEN")
    secrets = ROOT / "inventory.secrets.yaml"
    if not token and secrets.exists():
        sec = yaml.safe_load(open(secrets)) or {}
        token = sec.get("grafana_token") or (sec.get("defaults") or {}).get("grafana_token")
    if not token:
        sys.exit("❌ Sem credenciais do Grafana: pôr grafana_token em inventory.secrets.yaml (ver o topo do script).")
    return f"Bearer {token}"


def render(grafana, header, uid, panel_id, start, end, width, height, theme):
    q = urllib.parse.urlencode({
        "orgId": 1, "panelId": panel_id, "from": int(start * 1000), "to": int(end * 1000),
        "width": width, "height": height, "theme": theme, "tz": "Europe/Lisbon",
        "var-node": "All", "var-mode": "All",
    })
    req = urllib.request.Request(f"{grafana}/render/d-solo/{uid}/_?{q}")
    req.add_header("Authorization", header)
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if not data.startswith(b"\x89PNG"):
        raise RuntimeError("o Grafana não devolveu uma imagem (credenciais erradas?)")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="24h", help="procurar runs nas últimas ... (ex: 3h, 2d)")
    ap.add_argument("--run-filter", help="só runs cujo run_id contém este texto")
    ap.add_argument("--last", help="ignorar runs e exportar só os últimos ... (ex: 20m)")
    ap.add_argument("--all-panels", action="store_true", help="todos os painéis (por defeito só os gráficos por nó)")
    ap.add_argument("--grafana", default="http://localhost:3000")
    ap.add_argument("--auth", help="utilizador:password (por defeito usa grafana_token dos secrets)")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    ap.add_argument("--size", default="1200x450", help="LARGURAxALTURA em píxeis")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "grafana"))
    args = ap.parse_args()

    if args.last:
        now = time.time()
        windows = [{"run_id": f"ultimos_{args.last}_{time.strftime('%Y%m%d_%H%M')}",
                    "start": now - parse_duration(args.last), "end": now}]
    else:
        windows = find_runs(parse_duration(args.since), args.run_filter)
        if not windows:
            sys.exit(f"❌ Nenhum run nas últimas {args.since}. Usar --last 20m para exportar só um intervalo.")

    header = auth_header(args.auth)
    todo = panels(args.all_panels)
    width, height = args.size.split("x")
    for w in windows:
        out = Path(args.out) / w["run_id"]
        out.mkdir(parents=True, exist_ok=True)
        start, end = w["start"] - PAD_S, w["end"] + PAD_S
        print(f"🖼  {w['run_id']} ({end - start:.0f} s) -> {out}")
        for uid, dash, pid, title in todo:
            try:
                png = render(args.grafana, header, uid, pid, start, end, width, height, args.theme)
                (out / f"{dash}__{slug(title)}.png").write_bytes(png)
                print(f"   ✅ {dash}: {title}")
            except Exception as e:
                print(f"   ❌ {dash}: {title} ({e})")
                if "404" in str(e) or "500" in str(e):
                    print("      O renderer está a correr? (cd control && docker compose up -d)")


if __name__ == "__main__":
    main()
