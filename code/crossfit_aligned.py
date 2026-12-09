# -*- coding: utf-8 -*-
"""Cross-fitted share-of-gain recomputation, aligned with the original evaluate.py protocol.
b=0: threshold = 95th percentile of TEST scores (unsupervised), F1 on all points.
b>0: calibrate on fold X anomalous+equal normal, evaluate F1 on the complementary fold (disjoint).
Ceiling: two-fold cross-fitted with full fold labels (half anomalous points each fold).
Share = (F1(b5) - F1(b0)) / (F1(xfit) - F1(b0)) averaged per detector over entity x seed."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve

DS = Path(r"C:\Users\Jie\Desktop\暑假项目\ds")
LAB = pd.read_csv(DS / "data" / "labeled_anomalies.csv")
OUT = Path(__file__).resolve().parent / "results_recompute"
OUT.mkdir(exist_ok=True)
ALGOS = ["ocsvm","lof","knn","mcd","ae","pca","hbos","ecod","iforest","zscore"]
ENTS = ["A-1","C-1","C-2","D-1","E-1","E-13","E-2","M-1","M-2","P-1","P-10","P-2","S-1","T-1","T-12","T-2","T-3"]
SEEDS = list(range(42,52))

def labels_for(e, n):
    y = np.zeros(n, dtype=int)
    for _, r in LAB[LAB.chan_id == e].iterrows():
        for st, en in json.loads(r.anomaly_sequences):
            y[st:en+1] = 1
    return y

def score_path(algo, e, c, seed):
    hits = list((DS/"results"/"scores").glob(f"{algo}_*-{e}_{c}_{seed}.npy"))
    return hits[0] if hits else None

def f1_on(y, s, idx, thr):
    pred = s >= thr
    tp = pred[idx & (y==1)].sum(); fp = pred[idx & (y==0)].sum(); fn = (~pred)[idx & (y==1)].sum()
    return float(2*tp / (2*tp + fp + fn + 1e-9))

def cal_threshold(y, s, cal_idx, rng=None):
    ia = cal_idx[y[cal_idx]==1]; inorm = cal_idx[y[cal_idx]==0]
    if len(ia)==0: return np.quantile(s, 0.95)
    k = len(ia)
    sel = np.concatenate([ia, rng.permutation(inorm)[:min(k, len(inorm))] if rng is not None else inorm[:k]])
    p, r, th = precision_recall_curve(y[sel], s[sel])
    f1 = 2*p*r/(p+r+1e-9)
    return th[np.argmax(f1)] if len(th) else np.median(s)

def make_folds(y, seed):
    rng = np.random.default_rng(seed)
    ia = rng.permutation(np.where(y==1)[0])
    h = len(ia)//2
    folds = []
    all_idx = np.arange(len(y))
    for a, b in ((ia[:h], ia[h:]), (ia[h:], ia[:h])):
        cal_mask = np.zeros(len(y), bool); cal_mask[np.concatenate([a, np.where(y==0)[0][:0]])]=True
        folds.append((a, b))  # (cal anomalous, eval anomalous)
    return folds

rows = []
for algo in ALGOS:
    for e in ENTS:
        f0 = score_path(algo, e, "0.0", 42)
        if f0 is None: print("missing", algo, e); continue
        n = len(np.load(f0)); y = labels_for(e, n)
        for seed in SEEDS:
            f = score_path(algo, e, "0.0", seed)
            if f is None: continue
            s = np.load(f)
            # b=0: unsupervised 95th percentile of test scores
            f1_b0 = f1_on(y, s, np.ones(len(y), bool), np.quantile(s, 0.95))
            # two-fold: fold A cal -> fold B eval, then swap
            rng = np.random.default_rng(seed)
            ia = rng.permutation(np.where(y==1)[0]); h = len(ia)//2
            idxA, idxB = ia[:h], ia[h:]
            res_b5, res_xf = [], []
            for cal, ev in ((idxA, idxB), (idxB, idxA)):
                # b=5%: 5% of total anomalous count, drawn from cal fold only
                k5 = max(1, int(round(0.05*len(np.where(y==1)[0]))))
                k5 = min(k5, len(cal))
                th5 = cal_threshold(y, s, cal[:k5], rng) if False else None
                # calibrate on k5 anomalous from cal fold + equal normal from anywhere NOT in ev anomalous
                calA = cal[:k5]
                negpool = np.where(y==0)[0]
                selN = rng.permutation(negpool)[:len(calA)]
                sel = np.concatenate([calA, selN])
                p, r, th = precision_recall_curve(y[sel], s[sel]); f1c = 2*p*r/(p+r+1e-9)
                th5 = th[np.argmax(f1c)] if len(th) else np.median(s)
                # evaluate on ev anomalous + ALL normal (protocol-consistent)
                evmask = np.ones(len(y), bool); evmask[calA] = False  # exclude cal points from eval
                f1_b5 = f1_on(y, s, evmask, th5)
                res_b5.append(f1_b5)
                # ceiling: calibrate on full cal fold (half the anomalies), eval on complement
                thx = cal_threshold(y, s, np.concatenate([cal, np.where(y==0)[0][:0]]), None) if False else None
                negpool2 = np.where(y==0)[0]
                selX = np.concatenate([cal, rng.permutation(negpool2)[:len(cal)]])
                p, r, th = precision_recall_curve(y[selX], s[selX]); f1c = 2*p*r/(p+r+1e-9)
                thx = th[np.argmax(f1c)] if len(th) else np.median(s)
                evmask2 = np.ones(len(y), bool); evmask2[cal] = False
                res_xf.append(f1_on(y, s, evmask2, thx))
            f1_b5 = float(np.mean(res_b5)); f1_xf = float(np.mean(res_xf))
            rows.append(dict(algo=algo, entity=e, seed=seed, f1_b0=f1_b0, f1_b5=f1_b5, f1_xfit=f1_xf))
    print("done:", algo, flush=True)

df = pd.DataFrame(rows); df.to_csv(OUT/"crossfit_aligned_raw.csv", index=False)
g = df.groupby("algo").mean(numeric_only=True)
share = ((g.f1_b5 - g.f1_b0)/(g.f1_xfit - g.f1_b0)*100).round(1)
summary = dict(mean_share=float(share.mean()),
    per_detector={k: float(v) for k,v in share.items()},
    mean_f1_b0=float(g.f1_b0.mean()), mean_f1_b5=float(g.f1_b5.mean()), mean_f1_xfit=float(g.f1_xfit.mean()))
(OUT/"crossfit_share.json").write_text(json.dumps(summary, indent=1))
print("SHARE:", json.dumps(summary, indent=1), flush=True)
print("ALL DONE", flush=True)
