"""Posició del porter (i dels defenses) en el moment del xut.

StatsBomb guarda a cada xut un ``freeze_frame``: on era cada jugador quan es va
xutar. Per tant són dades disponibles en el moment del xut (no hi ha fuita).

Aquest mòdul descarrega els events dels partits que ja són a ``shots.csv``, es
queda només amb els freeze frames i calcula les variables de col·locació.
"""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import pandas as pd
import requests

from pipeline.config import (
    DOWNLOAD_WORKERS,
    GOAL_CENTER_Y,
    GOAL_POST_HIGH_Y,
    GOAL_POST_LOW_Y,
    GOAL_X,
    PROCESSED_DIR,
    REQUEST_TIMEOUT_SECONDS,
    STATSBOMB_RAW_BASE_URL,
)

CACHE_PATH = PROCESSED_DIR / "porters.csv"

GK_FEATURES = (
    "gk_dist_gol",    # distància del porter al centre de la porteria
    "gk_dist_xut",    # distància entre el porter i el xutador
    "gk_desviament",  # separació del porter respecte a la línia xutador-porteria
    "gk_profunditat", # gk_dist_gol / distància del xut (0 = sota pals)
    "gk_al_con",      # 1 si el porter és dins del triangle xutador-pals
)
DEF_FEATURES = ("def_al_con", "def_a_prop")

# Porteria lliure: quina part de la boca de gol es veu sense cap cos al davant.
# Es tiren 41 línies del xutador a punts de la línia de gol (entre pals) i es mira
# quines talla un jugador rival, que ocupa un cercle de radi R al voltant de la seva
# posició. Són variables acotades (0-1) i amb sentit físic: si el porter o els
# defenses s'aparten, la porteria lliure només pot créixer.
FREE_FEATURES = (
    "porta_lliure_porter",    # fracció no tapada pel porter
    "porta_lliure_defenses",  # fracció no tapada pels defenses
    "porta_lliure_total",     # fracció no tapada per ningú
)
# Variables del model "porteria lliure": substitueixen GK_FEATURES + DEF_FEATURES.
# gk_dist_xut queda fora: és gairebé la distància del xut, i el model l'usava com a
# tal (si s'allunyava el porter, l'xG baixava).
FREE_MODEL_FEATURES = FREE_FEATURES + ("gk_dist_gol", "def_a_prop")
GOAL_SAMPLES = 41
R_KEEPER = 1.5    # el porter tapa més: braços i estirada
R_DEFENDER = 0.6  # un defensa tapa aproximadament el cos


def _blocked(shooter, players, radius) -> List[bool]:
    """Per a cada punt de la boca de gol, cert si algun jugador talla la línia de xut."""
    sx, sy = shooter
    out = []
    for i in range(GOAL_SAMPLES):
        gx = GOAL_X
        gy = GOAL_POST_LOW_Y + (GOAL_POST_HIGH_Y - GOAL_POST_LOW_Y) * i / (GOAL_SAMPLES - 1)
        dx, dy = gx - sx, gy - sy
        length2 = dx * dx + dy * dy or 1e-9
        hit = False
        for px, py in players:
            t = ((px - sx) * dx + (py - sy) * dy) / length2
            if t <= 0:          # el jugador és darrere del xutador
                continue
            t = min(t, 1.0)
            if math.hypot(px - (sx + t * dx), py - (sy + t * dy)) < radius:
                hit = True
                break
        out.append(hit)
    return out


def free_goal(x: float, y: float, keeper, defenders) -> Dict[str, float]:
    """Fracció de porteria lliure (porter, defenses i total) per a un xut des de ``(x, y)``.

    Args:
        x, y: Posició del xutador.
        keeper: Posició ``(x, y)`` del porter, o ``None`` si no hi és.
        defenders: Llista de posicions ``(x, y)`` dels defenses rivals.
    """
    by_keeper = _blocked((x, y), [keeper] if keeper else [], R_KEEPER)
    by_defs = _blocked((x, y), defenders, R_DEFENDER)
    n = float(GOAL_SAMPLES)
    return {
        "porta_lliure_porter": 1 - sum(by_keeper) / n,
        "porta_lliure_defenses": 1 - sum(by_defs) / n,
        "porta_lliure_total": 1 - sum(a or b for a, b in zip(by_keeper, by_defs)) / n,
    }


def _inside_triangle(p, a, b, c) -> bool:
    """Cert si el punt ``p`` és dins del triangle ``abc``."""
    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    d = (cross(a, b, p), cross(b, c, p), cross(c, a, p))
    return not (min(d) < 0 and max(d) > 0)


def freeze_frame_features(x: float, y: float, frame: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Variables de porter i defenses per a un xut fet des de ``(x, y)``.

    Args:
        x: Coordenada x del xutador.
        y: Coordenada y del xutador.
        frame: Llista ``freeze_frame`` de l'event de StatsBomb.

    Returns:
        Diccionari amb el porter rival, la seva posició i les variables. Si el
        porter no surt al freeze frame, les variables de porter queden buides.
    """
    shooter = (x, y)
    low, high = (GOAL_X, GOAL_POST_LOW_Y), (GOAL_X, GOAL_POST_HIGH_Y)
    rivals = [pl for pl in frame if not pl.get("teammate", False)]
    keepers = [pl for pl in rivals if pl["position"]["name"] == "Goalkeeper"]
    defenders = [pl for pl in rivals if pl["position"]["name"] != "Goalkeeper"]

    out: Dict[str, Any] = {
        "def_al_con": sum(
            _inside_triangle(pl["location"], shooter, low, high) for pl in defenders
        ),
        "def_a_prop": sum(math.dist(pl["location"], shooter) <= 2.0 for pl in defenders),
    }
    out.update(free_goal(
        x, y,
        tuple(keepers[0]["location"][:2]) if keepers else None,
        [tuple(pl["location"][:2]) for pl in defenders],
    ))
    if not keepers:
        return out

    keeper = keepers[0]
    gx, gy = keeper["location"][:2]
    goal = (GOAL_X, GOAL_CENTER_Y)
    shot_dist = max(math.dist(shooter, goal), 0.5)
    ux, uy = (goal[0] - x) / shot_dist, (goal[1] - y) / shot_dist
    out.update({
        "gk_id": keeper["player"]["id"],
        "gk_nom": keeper["player"]["name"],
        "gk_x": gx,
        "gk_y": gy,
        "gk_dist_gol": math.dist((gx, gy), goal),
        "gk_dist_xut": math.dist((gx, gy), shooter),
        "gk_desviament": abs((gx - x) * uy - (gy - y) * ux),
        "gk_profunditat": math.dist((gx, gy), goal) / shot_dist,
        "gk_al_con": int(_inside_triangle((gx, gy), shooter, low, high)),
    })
    return out


def _match_frames(match_id: int) -> List[Dict[str, Any]]:
    """Descarrega un partit i retorna els freeze frames dels seus xuts."""
    url = f"{STATSBOMB_RAW_BASE_URL}/events/{match_id}.json"
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            events = response.json()
            break
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    return [
        {"shot_id": e["id"], "frame": e["shot"].get("freeze_frame", [])}
        for e in events
        if e["type"]["name"] == "Shot"
    ]


def load_goalkeeper_data(shots: pd.DataFrame) -> pd.DataFrame:
    """Retorna ``shots`` amb les variables del freeze frame afegides.

    El primer cop descarrega els partits (uns minuts) i desa el resultat a
    ``data/processed/porters.csv``; després llegeix aquest fitxer.
    """
    extra = pd.read_csv(CACHE_PATH) if CACHE_PATH.exists() else None
    if extra is not None and not set(FREE_FEATURES) <= set(extra.columns):
        extra = None  # memòria cau d'una versió anterior, sense porteria lliure
    if extra is None:
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            matches = pool.map(_match_frames, sorted(shots["match_id"].unique()))
            frames = {s["shot_id"]: s["frame"] for match in matches for s in match}
        rows = []
        for shot in shots.itertuples():
            frame = frames.get(shot.shot_id, [])
            row = {"shot_id": shot.shot_id}
            if frame:
                row.update(freeze_frame_features(shot.x, shot.y, frame))
            rows.append(row)
        extra = pd.DataFrame(rows).astype({"gk_id": "Int64"}).round(4)
        extra.to_csv(CACHE_PATH, index=False)

    merged = shots.merge(extra, on="shot_id", how="left", validate="one_to_one")
    return merged
