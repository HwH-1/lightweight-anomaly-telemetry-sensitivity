# -*- coding: utf-8 -*-
"""Recompute C1 share-of-gain + C4 entity-level significance from CACHED scores (no refitting)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve

DS = Path(r"C:\Users\Jie\Desktop\暑假项目\ds")
LAB = pd.read_csv(DS / "data" / "labeled_anomalies.csv")
OUT = Path(__file__).resolve().parent / "results_recompute"
OUT.mkdir(exist_ok=True)

ALGOS = ["ocsvm","lof","knn","mcd","ae","pca","hbos","ecod","iforest","zscore"]
ENTS = ["A-1","C-1","C-2","D-1","E-1","E-13","E-2","M-1","M-2","P-1","P-10","P-2","S-1","T-1","T-12","T-2","T-3"]
SEEDS = list(range(42,52))
C_LEVELS = ["0.0","0.01","0.05","0.1"]
B_LEVELS = ["0.0","0.05","0.2","1.0"]

def labels_for(e, n):
    y = np.zeros(n, dtype=int)
    for _, r in LAB[LAB.chan_id == e].iterrows():
        for st, en in json.loads(r.anomaly_sequences):
            y[st:en+1] = 1
    return y

def score_path(algo, e, c, seed):
    pref = "MSL" if e in ("C-1", "C-2", "M-1", "M-2", "P-10", "T-12") else "SMAP"
    f = DS / "results" / "scores" / f"{algo}_{pref}-{e}_{c}_{seed}.npy"
    if f.exists(): return f
    # fallback: glob
    hits = list((DS / "results" / "scores").glob(f"{algo}_*-{e}_{c}_{seed}.npy"))
    if hits: return hits[0]
    return f

def best_f1_disjoint(y, s, rng, budget_frac):
    """Split anomalous points into cal/eval; calibrate theta on cal, F1 on eval."""
    ia = np.where(y == 1)[0]; inorm = np.where(y == 0)[0]
    ia = rng.permutation(ia)
    nb = max(1, int(round(budget_frac * len(ia))))
    cal = ia[:nb]; ev_a = ia[nb:]
    if len(ev_a) == 0: return None
    cal_norm = rng.permutation(inorm)[:min(len(cal), len(inorm))]
    # candidate thresholds from unique scores
    su = np.unique(s)
    if len(su) > 400: su = np.quantile(s, np.linspace(0, 1, 400))
    def f1_at(th, idx_a, idx_n):
        pred = s >= th
        tp = pred[idx_a].sum(); fp = pred[idx_n].sum(); fn = len(idx_a) - tp
        return 2*tp / max(2*tp + fp + fn, 1)
    best, bth = -1, su[0]
    for th in su:
        f = f1_at(th, cal, cal_norm)
        if f > best: best, bth = f, th
    ev_n = rng.permutation(inorm)  # all normal points in eval (prevalence preserved approx)
    return f1_at(bth, ev_a, ev_n)

def oracle_f1(y, s):
    ia = np.where(y == 1)[0]; inorm = np.where(y == 0)[0]
    su = np.unique(s)
    if len(su) > 400: su = np.quantile(s, np.linspace(0, 1, 400))
    best = -1
    for th in su:
        pred = s >= th
        tp = pred[ia].sum(); fp = pred[inorm].sum(); fn = len(ia) - tp
        f = 2*tp / max(2*tp + fp + fn, 1)
        if f > best: best = f
    return best

# ---------- 1. Cross-fitted share of gain (contamination=0) ----------
rows = []
for algo in ALGOS:
    for e in ENTS:
        n = len(np.load(score_path(algo, e, "0.0", 42)))
        y = labels_for(e, n)
        for seed in SEEDS:
            f = score_path(algo, e, "0.0", seed)
            if not f.exists(): continue
            s = np.load(f); rng = np.random.default_rng(seed)
            b0 = best_f1_disjoint(y, s, rng, 0.0)
            b5 = best_f1_disjoint(y, s, rng, 0.05)
            b20 = best_f1_disjoint(y, s, rng, 0.20)
            # two-fold cross-fitted ceiling
            rng2 = np.random.default_rng(seed + 1000)
            ia = np.where(y == 1)[0]; rng2.shuffle(ia)
            h1, h2 = ia[:len(ia)//2], ia[len(ia)//2:]
            folds = []
            for cal_a, ev_a in ((h1, h2), (h2, h1)):
                inorm = np.where(y == 0)[0]
                cal_n = rng2.permutation(inorm)[:len(cal_a)]
                su = np.unique(s)
                if len(su) > 400: su = np.quantile(s, np.linspace(0, 1, 400))
                best, bth = -1, su[0]
                for th in su:
                    pred = s >= th
                    tp = pred[cal_a].sum(); fp = pred[cal_n].sum(); fn = len(cal_a) - tp
                    fv = 2*tp / max(2*tp + fp + fn, 1)
                    if fv > best: best, bth = fv, th
                ev_n = rng2.permutation(inorm)
                pred = s >= bth
                tp = pred[ev_a].sum(); fp = pred[ev_n].sum(); fn = len(ev_a) - tp
                folds.append(2*tp / max(2*tp + fp + fn, 1))
            xfit = float(np.mean(folds))
            rows.append(dict(algo=algo, entity=e, seed=seed, f1_b0=b0, f1_b5=b5, f1_b20=b20, f1_xfit=xfit))
    print("share done:", algo, flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / "crossfit_raw.csv", index=False)
g = df.groupby("algo").mean(numeric_only=True)
share = ((g.f1_b5 - g.f1_b0) / (g.f1_xfit - g.f1_b0) * 100).round(1)
summary = dict(
    mean_share=float(share.mean()),
    per_detector={k: float(v) for k, v in share.items()},
    mean_f1_b0=float(g.f1_b0.mean()), mean_f1_b5=float(g.f1_b5.mean()),
    mean_f1_b20=float(g.f1_b20.mean()), mean_f1_xfit=float(g.f1_xfit.mean()),
)
(OUT / "crossfit_share.json").write_text(json.dumps(summary, indent=1))
print("SHARE SUMMARY:", json.dumps(summary, indent=1), flush=True)

# ---------- 2. Entity-level significance (harsh: c=0.1, b=0) ----------
from scipy.stats import wilcoxon
ent_ap = {}
for algo in ALGOS:
    vals = []
    for e in ENTS:
        aps = []
        for seed in SEEDS:
            f = score_path(algo, e, "0.1", seed)
            if not f.exists(): continue
            s = np.load(f)
            n = len(s); y = labels_for(e, n)
            from sklearn.metrics import average_precision_score
            aps.append(average_precision_score(y, s))
        vals.append(np.mean(aps))
    ent_ap[algo] = np.array(vals)
pvals = {}
for algo in ALGOS:
    if algo == "lof": continue
    try:
        st, p = wilcoxon(ent_ap["lof"], ent_ap[algo])
        pvals[algo] = float(p)
    except Exception as ex:
        pvals[algo] = None
holm_order = sorted([a for a in pvals if pvals[a] is not None], key=lambda a: pvals[a])
m = len(holm_order); adj = {}
for i, a in enumerate(holm_order):
    adj[a] = min(1.0, pvals[a] * (m - i))
sig = dict(reference="lof", entity_means={a: [float(x) for x in v] for a, v in ent_ap.items()},
           raw_p=pvals, holm_p=adj)
(OUT / "entity_level_significance.json").write_text(json.dumps(sig, indent=1))
print("SIGNIFICANCE (Holm):", json.dumps({k: f"{v:.3e}" for k, v in adj.items()}), flush=True)
print("ALL DONE", flush=True)
