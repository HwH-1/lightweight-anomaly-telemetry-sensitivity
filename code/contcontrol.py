# -*- coding: utf-8 -*-
"""Continuous-features-only contamination control (S10).
Injects noise only into continuous columns (non cmd_*), same grid/seeds; scores to
results_scores_contcontrol/; AP evaluation identical to evaluate.py."""
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, r"C:\Users\Jie\Desktop\暑假项目\ds")
import config as C, data_utils as D, models as M
from sklearn.metrics import average_precision_score

SCORE_DIR = r"C:\Users\Jie\Desktop\暑假项目\ds\results_scores_contcontrol"
os.makedirs(SCORE_DIR, exist_ok=True)
# continuous mask: first column is value (continuous), cmd_* are binary.
# feat cache stores value + cmd_* columns; find binary columns by {0,1} values.
def inject_cont_only(Xtr, rate, rng):
    if rate <= 0: return Xtr.copy()
    X = Xtr.copy()
    binary = np.all(np.isin(X, [0.0, 1.0]) | np.isnan(X), axis=0)
    cont = np.where(~binary)[0]
    n = len(X); k = int(n*rate)
    idx = rng.choice(n, k, replace=False)
    scale = X[:, cont].std(axis=0).mean() + 1e-6
    X[np.ix_(idx, cont)] += rng.randn(k, len(cont)) * 4 * scale
    return X

channels = ["SMAP:P-1","SMAP:P-2","SMAP:E-1","SMAP:E-2","SMAP:E-13","SMAP:D-1","SMAP:A-1","SMAP:S-1","SMAP:T-1","SMAP:T-2","MSL:C-1","MSL:C-2","MSL:M-1","MSL:M-2","MSL:T-3","MSL:S-1","MSL:P-10","MSL:T-12"]
rows = []
t0 = time.time()
for chan in channels:
    _, c = chan.split(":")
    try: Xtr0, Xte, yte = D.load_channel(chan)
    except Exception as e: print("skip", chan, e, flush=True); continue
    for contam in C.CONTAMINATION_LEVELS:
        for seed in range(42, 52):
            rng = np.random.RandomState(seed)
            Xtr = inject_cont_only(Xtr0, contam, rng)
            for algo in C.ALGORITHMS:
                p = os.path.join(SCORE_DIR, f"{algo}_{chan.replace(':','-')}_{contam}_{seed}.npy")
                if os.path.exists(p):
                    s = np.load(p)
                else:
                    try:
                        s = M.SCORERS[algo](Xtr, Xte, seed); np.save(p, s)
                    except Exception as e:
                        print("ERR", algo, chan, e, flush=True); continue
                ap = average_precision_score(yte, s) if len(np.unique(yte))>1 else float("nan")
                rows.append(f"{algo},{chan},{contam},{seed},{ap:.6f}\n")
    print("done", chan, f"{(time.time()-t0)/60:.1f}min", flush=True)

with open(os.path.join(SCORE_DIR, "contcontrol_ap.csv"), "w") as f:
    f.write("algo,channel,contamination,seed,ap\n"); f.writelines(rows)
print("ALL DONE", flush=True)
