#!/usr/bin/env python3
"""
Gera um dataset SINTÉTICO de deteções de pose (formato das tabelas raw_<nó> do detetor), para
desenvolver/testar offline sem encenar no lab.

Como funciona:
  - o guião (docs/cenarios/*.csv) diz o que a pessoa faz em cada segundo e em que zona;
  - cada ação gera um esqueleto 3D (17 keypoints COCO) com variação aleatória
    (altura, ângulos dos braços, profundidade do agachamento, orientação do corpo...);
  - o esqueleto é projetado em CADA câmara que cobre a zona (posição/altura da câmara reais
    da cena abaixo), por isso todas veem o MESMO evento de ângulos diferentes;
  - ruído típico do YOLO: confiança dos keypoints mais baixa ao longe, nos membros do lado
    oculto e fora da imagem (pés cortados), ruído nos píxeis e falhas de deteção.

Saída (em <out>/):
  <nó>/raw_<nó>.parquet   mesmas colunas que data_exports/raw_<nó>
  events.csv              ground truth no formato do tools/event_logger.py
  meta.yaml               parâmetros usados (para reproduzir)

Uso:
  python3 tools/synth_detections.py docs/cenarios/treino_v2.csv --out experiments/synth/treino --seed 1
  python3 tools/synth_detections.py docs/cenarios/cenario_A_v2.csv --out experiments/synth/teste --seed 2
  (--all-cams: todas as câmaras veem todas as zonas; --reps N: repete o guião N vezes)
Para usar no sistema (fase de treino nos Pis): tools/synth_inject.py

NOTA para o artigo: dados sintéticos servem para desenvolver e para ablações; a avaliação
final deve ter pelo menos um conjunto real.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Cena: câmaras (posição em metros, x/z no chão, y = altura) e que câmaras cobrem cada zona.
# Editar aqui para mudar a cobertura. W x H da imagem do detetor.
# ---------------------------------------------------------------------------
IMG_W, IMG_H, FOCAL = 1080, 1920, 1100
# NOTA: câmaras altas e perto, de frente para alguém de cócoras, veem os joelhos ABAIXO das
# ancas (perspetiva) e a regra knees_above_hip falha; de lado funciona. Medir as alturas reais.
CAMERAS = {
    "rasp1": {"pos": (-1.0, 2.0, 0.0)},
    "rasp2": {"pos": (3.0, 2.0, -1.5)},
    "rasp3": {"pos": (7.0, 1.8, 3.5)},
    "rasp4": {"pos": (8.0, 2.0, 7.0)},
    "rasp5": {"pos": (2.0, 1.9, 8.5)},
}
ZONES = {  # centro da zona (x, z), raio onde a pessoa se mexe, câmaras que a veem
    "A": {"center": (3.0, 3.0), "radius": 0.8, "cams": ["rasp2", "rasp3"]},
    "B": {"center": (5.5, 5.0), "radius": 0.8, "cams": ["rasp3", "rasp4"]},
    "C": {"center": (1.5, 5.5), "radius": 0.8, "cams": ["rasp1", "rasp5"]},
    "D": {"center": (2.5, 5.0), "radius": 0.6, "cams": ["rasp5"]},
}
P_MISS = 0.04          # prob. de o YOLO falhar a pessoa num frame
P_FEET_CUT = 0.75      # prob. (por câmara e segmento) de a imagem cortar abaixo dos joelhos

# Comprimentos (m) para uma pessoa de 1.75 m
TRUNK, UPPER, FORE, THIGH, SHIN = 0.50, 0.30, 0.27, 0.45, 0.44
SH_W, HIP_W = 0.19, 0.10
KP_BASE_CONF = np.array([.92, .9, .9, .8, .8, .88, .88, .82, .82, .78, .78, .8, .8, .7, .7, .6, .6])


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def arm(shoulder, side, elev, azim, flex):
    """elev: 0 = braço em baixo, 90 = horizontal, 180 = para cima; azim: 0 = para o lado,
    90 = para a frente; flex: dobra do cotovelo (0 = esticado)."""
    e, a = math.radians(elev), math.radians(azim)
    d = np.array([side * math.sin(e) * math.cos(a), -math.cos(e), math.sin(e) * math.sin(a)])
    elbow = shoulder + UPPER * d
    u = np.array([0.0, 1.0, 0.6])
    u = unit(u - u.dot(d) * d)  # dobra para a frente/cima, perpendicular ao braço
    f = math.radians(flex)
    wrist = elbow + FORE * unit(d * math.cos(f) + u * math.sin(f))
    return elbow, wrist


def knee_ik(hip, ankle):
    """Joelho entre anca e tornozelo (2 segmentos), dobrado para a frente (+z)."""
    v = ankle - hip
    dist = min(np.linalg.norm(v), THIGH + SHIN - 1e-3)
    a = (THIGH ** 2 - SHIN ** 2 + dist ** 2) / (2 * dist)
    h = math.sqrt(max(THIGH ** 2 - a ** 2, 0))
    d = unit(v)
    ref = np.array([0.0, 0.6, 1.0])  # joelho dobra para a frente e para cima
    perp = unit(ref - ref.dot(d) * d)
    return hip + a * d + h * perp


def skeleton(rng, action, phase, instr=""):
    """Esqueleto 3D (17x3) no referencial do corpo (y para cima, +z = para onde está virado).
    phase in [0,1]: posição dentro do segmento (para repetir o gesto 2-3x com transições)."""
    # intensidade do gesto: sobe e desce 2-3 vezes no segmento (frames de transição = ambíguos)
    # (gesto mantido ~2/3 do tempo; o resto são transições, que geram frames ambíguos)
    reps = 2.5
    k = 0.5 - 0.5 * math.cos(2 * math.pi * reps * phase)
    k = min(1.0, k * 4)

    pelvis_y, pelvis_z, pitch = 0.95, 0.0, rng.normal(3, 3)
    ankles_z = np.array([0.0, 0.0])
    walking = action in ("PRESENCA",)
    arms = {s: (rng.uniform(5, 20), rng.uniform(-10, 40), rng.uniform(10, 35)) for s in (1, -1)}

    if action == "QUEDA":  # de cócoras até ao chão
        depth = rng.uniform(0.8, 1.0) * k
        pelvis_y = 0.95 - depth * rng.uniform(0.62, 0.72)
        pelvis_z = -0.25 * depth
        pitch = 30 * depth + rng.normal(0, 6)
        # braços apoiados nos joelhos / à frente, dobrados
        arms = {s: (rng.uniform(20, 60), rng.uniform(60, 90), rng.uniform(40, 100)) for s in (1, -1)}
    elif action == "ARM_CADEIRA":  # sentado: joelhos ~ao nível das ancas
        pelvis_y = 0.95 - k * rng.uniform(0.42, 0.50)
        pelvis_z = -0.30 * k
        ankles_z = np.array([0.15, 0.15]) * k
        pitch = rng.normal(5, 5)
    elif action == "ARM_CAIXA":  # baixar-se: tronco dobrado, pernas quase esticadas
        pitch = k * rng.uniform(60, 90)
        pelvis_y = 0.95 - k * rng.uniform(0.05, 0.15)
        pelvis_z = -0.10 * k
        # braços pendurados na vertical (a apanhar a caixa)
        arms = {s: (rng.uniform(0, 25), rng.uniform(70, 90), rng.uniform(0, 25)) for s in (1, -1)}
    elif action == "SOS":
        for s in (1, -1):
            wave = 12 * math.sin(2 * math.pi * 3 * phase + s)
            arms[s] = (20 + k * (rng.uniform(140, 165) + wave), rng.uniform(0, 50), rng.uniform(0, 30) * k)
    elif action == "ARM_UM_BRACO":
        s = 1 if rng.random() < 0.5 else -1
        arms[s] = (20 + k * rng.uniform(130, 160), rng.uniform(0, 40), rng.uniform(0, 30))
    elif action == "BRACO":
        s = 1 if phase < 0.5 else -1  # alterna o braço a meio do segmento
        azim = rng.uniform(30, 80) if "FRENTE" in instr.upper() else rng.uniform(0, 30)
        arms[s] = (15 + k * rng.uniform(65, 90), azim, rng.uniform(0, 20))
    elif action == "ARM_APONTAR":
        s = 1 if rng.random() < 0.5 else -1
        arms[s] = (15 + k * rng.uniform(45, 75), rng.uniform(30, 90), rng.uniform(55, 95))

    P = np.array([0.0, pelvis_y, pelvis_z])
    p = math.radians(pitch)
    up = np.array([0.0, math.cos(p), math.sin(p)])
    S = P + TRUNK * up
    sh = {1: S + [SH_W, 0, 0], -1: S - [SH_W, 0, 0]}
    hip = {1: P + [HIP_W, 0, 0], -1: P - [HIP_W, 0, 0]}
    step = 0.12 * math.sin(2 * math.pi * 4 * phase) if walking else 0.0
    ank = {s: np.array([s * 0.12, 0.08, ankles_z[0] + s * step]) for s in (1, -1)}
    knee = {s: knee_ik(hip[s], ank[s]) for s in (1, -1)}
    el, wr = {}, {}
    for s in (1, -1):
        e, a, f = arms[s]
        el[s], wr[s] = arm(sh[s], s, e, a, f)
    head = S + 0.20 * up + np.array([0, 0, 0.08])
    fwd = np.array([0, 0, 1.0])
    kp = np.zeros((17, 3))
    kp[0] = head + 0.02 * fwd
    kp[1], kp[2] = head + [0.03, 0.04, -0.01], head + [-0.03, 0.04, -0.01]
    kp[3], kp[4] = head + [0.07, 0.02, -0.08], head + [-0.07, 0.02, -0.08]
    kp[5], kp[6] = sh[1], sh[-1]
    kp[7], kp[8] = el[1], el[-1]
    kp[9], kp[10] = wr[1], wr[-1]
    kp[11], kp[12] = hip[1], hip[-1]
    kp[13], kp[14] = knee[1], knee[-1]
    kp[15], kp[16] = ank[1], ank[-1]
    return kp


def to_world(kp, yaw_deg, pos, height):
    y = math.radians(yaw_deg)
    R = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    return (kp * (height / 1.75)) @ R.T + np.array([pos[0], 0.0, pos[1]])


def project(rng, kp_world, yaw_deg, cam_pos, cut_h):
    """Projeta na câmara (a olhar para a pessoa) -> keypoints [x, y, conf] e bbox, ou None."""
    C = np.array(cam_pos, dtype=float)
    target = kp_world[[5, 6, 11, 12]].mean(axis=0)
    fwd = unit(target - C)
    right = unit(np.cross(fwd, [0, 1, 0]))
    down = np.cross(fwd, right)
    rel = kp_world - C
    z = rel @ fwd
    u = IMG_W / 2 + FOCAL * (rel @ right) / z
    v = IMG_H / 2 + FOCAL * (rel @ down) / z
    dist = float(np.linalg.norm(target - C))

    # lado do corpo virado para a câmara: keypoints do lado oculto têm confiança mais baixa
    y = math.radians(yaw_deg)
    body_right = np.array([math.cos(y), 0, -math.sin(y)])  # +x do corpo (lado "esquerdo" COCO)
    to_cam = unit(C - target)
    facing = float(np.array([math.sin(y), 0, math.cos(y)]) @ to_cam)  # 1 = de frente
    side_vis = float(body_right @ to_cam)  # >0: lado esquerdo (índices ímpares) visível

    h_px = max(v.max() - v.min(), 1)
    u = u + rng.normal(0, 0.012 * h_px, 17)
    v = v + rng.normal(0, 0.012 * h_px, 17)
    conf = KP_BASE_CONF * math.exp(-max(dist - 3, 0) / 9) * rng.uniform(0.85, 1.05, 17)
    if abs(facing) < 0.5:  # de lado: o braço/perna do lado oculto quase não se vê
        hidden = [i for i in range(5, 17) if (i % 2 == 1) == (side_vis < 0)]
        conf[hidden] *= rng.uniform(0.25, 0.6)
    if facing < -0.3:  # de costas: cara não se vê
        conf[:5] *= 0.2
    # cut_h: a imagem/ROI só mostra acima desta altura (m) -> pés (e às vezes canelas) cortados
    out = (u < 0) | (u >= IMG_W) | (v < 0) | (v >= IMG_H) | (kp_world[:, 1] < cut_h)
    conf[out] = rng.uniform(0.0, 0.08, out.sum())
    conf = np.clip(conf, 0, 0.99)

    vis = conf > 0.3
    if vis.sum() < 4 or not (0 < u[vis].mean() < IMG_W):
        return None
    pad = 0.04 * h_px
    box = (u[vis].min() - pad, v[vis].min() - pad, u[vis].max() + pad, v[vis].max() + pad)
    box = tuple(int(np.clip(b, 0, lim)) for b, lim in zip(box, (IMG_W, IMG_H, IMG_W, IMG_H)))
    box_conf = float(np.clip(rng.normal(0.86 - 0.025 * max(dist - 3, 0), 0.06), 0.3, 0.97))
    kpts = [[float(a), float(b), float(c)] for a, b, c in zip(u, v, conf)]
    return box_conf, box, kpts


def spurious_detection(rng, cam_pos):
    """
    Deteção FALSA típica de uma câmara má (reflexo, pessoa ao fundo, oclusão): uma "pose" com
    ar de perigo, caixa com confiança no limite (0.50-0.62, passa o confidence_min das regras)
    e keypoints pouco confiáveis (0.30-0.45). Qualidade da deteção ~0.2 (as verdadeiras ~0.5).
    """
    action = rng.choice(["SOS", "BRACO", "QUEDA"])
    C = np.array(cam_pos, dtype=float)
    ang = rng.uniform(0, 2 * math.pi)
    pos = (C[0] + 4 * math.cos(ang), C[2] + 4 * math.sin(ang))
    yaw = math.degrees(math.atan2(C[0] - pos[0], C[2] - pos[1])) + rng.uniform(-30, 30)
    kp = to_world(skeleton(rng, action, 0.2), yaw, pos, rng.uniform(1.6, 1.9))
    det = project(rng, kp, yaw, cam_pos, 0.0)
    if det is None:
        return None
    _, box, kpts = det
    kpts = [[x, y, float(rng.uniform(0.30, 0.45))] for x, y, _ in kpts]
    return float(rng.uniform(0.50, 0.62)), box, kpts


def empty_row(ts):
    return {"ts": ts, "roi_id": 1000000, "label_type": "none", "confidence": -999.0,
            "keypoints": [[-1.0, -1.0, -1.0]] * 17,
            "box_x1": -500, "box_y1": -500, "box_x2": -500, "box_y2": -500}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", help="guião (docs/cenarios/*.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=1.0, help="frames por segundo por câmara")
    ap.add_argument("--reps", type=int, default=1, help="repetições do guião seguidas")
    ap.add_argument("--start", type=float, default=1.8e9, help="ts (epoch) do início")
    ap.add_argument("--noisy-cam", default="", help="câmara(s) com deteções FALSAS, ex: rasp4 ou rasp4,rasp5")
    ap.add_argument("--noise-rate", type=float, default=0.3, help="prob. de uma deteção falsa por frame")
    ap.add_argument("--occluded-cam", default="", help="câmara(s) que perdem a pessoa (oclusão), ex: rasp2")
    ap.add_argument("--occlusion-rate", type=float, default=0.7, help="prob. de perder a pessoa por frame")
    ap.add_argument("--all-cams", action="store_true",
                    help="todas as câmaras veem todas as zonas (dataset de treino para os 5 nós)")
    args = ap.parse_args()
    if args.all_cams:
        for z in ZONES.values():
            z["cams"] = list(CAMERAS)

    rng = np.random.default_rng(args.seed)
    rng_noise = np.random.default_rng(args.seed + 1000)  # ruído à parte: as deteções reais ficam iguais
    noisy = {c for c in args.noisy_cam.split(",") if c}
    occluded = {c for c in args.occluded_cam.split(",") if c}
    script = list(csv.DictReader(open(args.script)))
    out = Path(args.out)
    rows = {c: [] for c in CAMERAS}
    events = []
    t0 = args.start
    for rep in range(args.reps):
        for seg in script:
            a, b = float(seg["inicio_s"]), float(seg["fim_s"])
            action, zone = seg["acao"], seg["zona"]
            z = ZONES.get(zone)
            # parâmetros fixos no segmento: pessoa, posição, orientação, pés cortados por câmara
            height = rng.uniform(1.62, 1.90)
            ang, rad = rng.uniform(0, 2 * math.pi), rng.uniform(0, z["radius"]) if z else 0
            pos0 = (z["center"][0] + rad * math.cos(ang), z["center"][1] + rad * math.sin(ang)) if z else None
            # orientação: virado para UMA das câmaras da zona, à sorte (± 45°), para todas terem
            # vistas de frente, de lado e de costas; de perfil se o guião disser "DE LADO"
            instr = seg.get("instrucao", "")
            if z:
                facing_cam = CAMERAS[z["cams"][rng.integers(len(z["cams"]))]]["pos"]
                cx, cz = facing_cam[0] - pos0[0], facing_cam[2] - pos0[1]
                yaw0 = math.degrees(math.atan2(cx, cz)) + rng.uniform(-45, 45)
                if "DE LADO" in instr.upper():
                    yaw0 += rng.choice([-90, 90])
            cut = {c: rng.uniform(0.12, 0.35) if rng.random() < P_FEET_CUT else 0.0 for c in CAMERAS}
            events.append({"tag": f"synth_rep{rep + 1}", "segmento": len(events), "acao": action, "zona": zone,
                           "n_camaras": seg["n_camaras"], "esperado": seg["esperado_min_nos_2"],
                           "inicio_ts": t0 + a, "fim_ts": t0 + b, "inicio": "", "fim": "", "nota": "sintético"})
            n = max(1, int(round((b - a) * args.fps)))
            for i in range(n):
                phase = (i + 0.5) / n
                ts = t0 + a + i / args.fps
                if z:
                    drift = 0.25 if action == "PRESENCA" else 0.05
                    pos = (pos0[0] + drift * math.sin(3 * phase + ang), pos0[1] + drift * math.cos(2 * phase))
                    yaw = yaw0 + (60 * math.sin(2 * math.pi * phase) if action == "PRESENCA" else rng.normal(0, 5))
                    kp_w = to_world(skeleton(rng, action, phase, instr), yaw, pos, height)
                for cam, cfg in CAMERAS.items():
                    t_cam = ts + rng.uniform(0, 0.03)
                    dets = []
                    if z and cam in z["cams"] and rng.random() > P_MISS:
                        det = project(rng, kp_w, yaw, cfg["pos"], cut[cam])
                        # oclusão (máquina/pessoa à frente): a câmara perde a pessoa
                        if not (cam in occluded and rng_noise.random() < args.occlusion_rate):
                            dets.append(det)
                    if cam in noisy and rng_noise.random() < args.noise_rate:
                        dets.append(spurious_detection(rng_noise, cfg["pos"]))
                    dets = [d for d in dets if d is not None]
                    if not dets:
                        rows[cam].append(empty_row(t_cam))
                    for conf, (x1, y1, x2, y2), kpts in dets:
                        rows[cam].append({"ts": t_cam, "roi_id": 1, "label_type": "person", "confidence": conf,
                                          "keypoints": kpts, "box_x1": x1, "box_y1": y1, "box_x2": x2, "box_y2": y2})
        t0 += float(script[-1]["fim_s"]) + 30

    for cam, r in rows.items():
        d = out / cam
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(r).to_parquet(d / f"raw_{cam}.parquet", index=False)
    pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    yaml.safe_dump({"script": args.script, "seed": args.seed, "all_cams": args.all_cams,
                    "noisy_cam": sorted(noisy), "noise_rate": args.noise_rate if noisy else 0,
                    "occluded_cam": sorted(occluded), "occlusion_rate": args.occlusion_rate if occluded else 0, "fps": args.fps, "reps": args.reps,
                    "cameras": {k: list(v["pos"]) for k, v in CAMERAS.items()},
                    "zones": ZONES, "p_miss": P_MISS, "p_feet_cut": P_FEET_CUT},
                   open(out / "meta.yaml", "w"), allow_unicode=True, sort_keys=False)
    n_det = {c: sum(x["label_type"] == "person" for x in r) for c, r in rows.items()}
    print(f"✅ {out}: {len(events)} segmentos | deteções por câmara: {n_det}")


if __name__ == "__main__":
    main()
