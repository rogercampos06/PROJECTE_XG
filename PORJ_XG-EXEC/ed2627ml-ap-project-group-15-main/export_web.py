"""Exporta el model i les dades per a la web app.

Ús (des de l'arrel del projecte, després de python main.py):
    python export_web.py web/data.json
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

sys.path.insert(0, ".")
from pipeline.config import PROCESSED_DIR
from pipeline.goalkeeper import FREE_MODEL_FEATURES, GK_FEATURES, freeze_frame_features, load_goalkeeper_data
from run_porters import design, make_model, FEATURE_SETS
from models.setmana3.clustering import build_profiles, STYLE_FEATURES

OUT = sys.argv[1]
shots = load_goalkeeper_data(pd.read_csv(PROCESSED_DIR / "shots.csv"))
df = shots.loc[shots["is_penalty"] == 0].dropna(subset=list(GK_FEATURES)).reset_index(drop=True)
y = df["goal"].to_numpy()
print("xuts", len(df))

def export_logreg(extra):
    xtr, _ = design(df, df.iloc[:5], extra, nonlinear=True)
    pipe = make_model("logreg").fit(xtr, y)
    sc, lr = pipe[0], pipe[1]
    return pipe, {"cols": list(xtr.columns), "mean": sc.mean_.round(8).tolist(),
                  "scale": sc.scale_.round(8).tolist(), "coef": lr.coef_[0].round(8).tolist(),
                  "intercept": float(lr.intercept_[0])}

models = {}
pipes = {}
for name in ("base", "porteria_lliure"):
    pipes[name], models[name] = export_logreg(FEATURE_SETS[name])

# Vectors de prova per comprovar la implementació JS: escenes sintètiques amb posicions
rng = np.random.default_rng(1)
tests = []
for i in rng.choice(len(df), 40, replace=False):
    r = df.iloc[i]
    gk = (float(rng.uniform(100, 120)), float(rng.uniform(20, 60)))
    defs = [(float(rng.uniform(95, 120)), float(rng.uniform(25, 55))) for _ in range(int(rng.integers(0, 5)))]
    frame = [{"location": list(gk), "teammate": False, "position": {"name": "Goalkeeper"}, "player": {"id": 0, "name": ""}}] + \
            [{"location": list(d), "teammate": False, "position": {"name": "CB"}, "player": {"id": 0, "name": ""}} for d in defs]
    row = r.copy()
    for k, v in freeze_frame_features(r["x"], r["y"], frame).items():
        row[k] = v
    one = pd.DataFrame([row])
    t = {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in
         ["x", "y", "body_part", "shot_type", "technique", "play_pattern", "first_time", "one_on_one", "under_pressure"]}
    t.update(gk=list(gk), defs=[list(d) for d in defs])
    for name in pipes:
        xt = design(df, one, FEATURE_SETS[name], nonlinear=True)[1]
        t["p_" + name] = float(pipes[name].predict_proba(xt)[0, 1])
    tests.append(t)

# xG out-of-fold per partit (mateix esquema que run_porters)
def oof(extra):
    p = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=5).split(df, groups=df["match_id"]):
        a, b = design(df.iloc[tr], df.iloc[te], extra, nonlinear=True)
        p[te] = make_model("logreg").fit(a, y[tr]).predict_proba(b)[:, 1]
    return p

df["xg_base"] = oof(())
df["xg"] = oof(FREE_MODEL_FEATURES)

edges = [0, .03, .06, .1, .15, .2, .3, .4, .55, .7, 1.0001]
def calib(p):
    out = []
    b = np.digitize(p, edges) - 1
    for k in range(len(edges) - 1):
        m = b == k
        if m.sum() >= 30:
            out.append([round(float(p[m].mean()), 4), round(float(y[m].mean()), 4), int(m.sum())])
    return out
calibration = {"Logística base": calib(df["xg_base"].to_numpy()),
               "Logística porteria lliure": calib(df["xg"].to_numpy()),
               "StatsBomb": calib(df["statsbomb_xg"].to_numpy())}

# Fitxes de jugadors
prof = build_profiles(df.assign(xg=df["xg"]), min_shots=30)
X = StandardScaler().fit_transform(prof[STYLE_FEATURES])
lab = KMeans(n_clusters=2, n_init=50, random_state=42).fit_predict(X)
if prof["dist_mitjana"][lab == 0].mean() < prof["dist_mitjana"][lab == 1].mean():
    lab = 1 - lab  # 0 = segona línia, 1 = àrea
prof["cluster"] = lab
print(prof.groupby("cluster")[["dist_mitjana", "pct_fora_area", "pct_cap", "xg_per_xut"]].mean())
team = df.groupby("player")["team"].agg(lambda s: s.value_counts().index[0])
comps = df.groupby("player")["competition"].agg(lambda s: sorted(set(c.split(" 20")[0] for c in s)))
body = {"Right Foot": 0, "Left Foot": 1, "Head": 2, "Other": 3}
players = []
for name, r in prof.iterrows():
    s = df.loc[df["player"] == name]
    players.append({
        "n": name, "t": team[name], "c": comps[name], "k": int(r["cluster"]),
        "shots": len(s), "goals": int(s["goal"].sum()),
        "xg": round(float(s["xg"].sum()), 2), "xgb": round(float(s["xg_base"].sum()), 2),
        "sb": round(float(s["statsbomb_xg"].sum()), 2),
        "prof": {f: round(float(r[f]), 4) for f in STYLE_FEATURES},
        "s": [[round(a, 1), round(b, 1), round(float(p), 3), int(g), body.get(bp, 3)]
              for a, b, p, g, bp in zip(s["x"], s["y"], s["xg"], s["goal"], s["body_part"])],
    })
players.sort(key=lambda p: -p["shots"])
style_mean = prof.groupby("cluster")[STYLE_FEATURES].mean().round(4).to_dict(orient="index")
pct = {f: np.percentile(prof[f], [5, 50, 95]).round(4).tolist() for f in STYLE_FEATURES}

R = "outputs/porters/"
data = {
    "models": models, "tests": tests, "calibration": calibration,
    "comparison": pd.read_csv(R + "comparacio_models.csv").round(5).to_dict(orient="records"),
    "sanity": pd.read_csv(R + "proves_sentit_comu.csv").round(4).to_dict(orient="records"),
    "ood": pd.read_csv(R + "ood_mundials.csv").round(5).to_dict(orient="records"),
    "positioning": pd.read_csv(R + "efecte_collocacio.csv").round(4).to_dict(orient="records"),
    "keepers": pd.read_csv(R + "porters.csv").round(3).to_dict(orient="records"),
    "keepers_summary": pd.read_csv(R + "porters_resum.csv").to_dict(orient="records"),
    "test_s3": pd.read_csv("outputs/test_results.csv").round(5).to_dict(orient="records"),
    "players": players, "cluster_means": style_mean, "style_pct": pct,
    "meta": {"shots": int(len(df)), "matches": int(df["match_id"].nunique()),
             "goals": int(y.sum()), "players": len(players)},
}
def _clean(o):  # NaN no és JSON vàlid: el navegador no el llegeix
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


data = _clean(data)
json.dump(data, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
print("players", len(players), "bytes", len(json.dumps(data)))
