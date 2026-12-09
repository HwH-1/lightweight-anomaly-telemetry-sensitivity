# -*- coding: utf-8 -*-
"""数据下载与预处理模块（真实 SMAP/MSL parquet 数据 + labeled_anomalies.csv 标注）。"""
import ast, glob, os
import numpy as np
import pandas as pd
import config as C

_LAB = None


def _labels():
    """加载 NASA telemanom labeled_anomalies.csv -> {chan_id: [[a,b],...]}"""
    global _LAB
    if _LAB is None:
        df = pd.read_csv(os.path.join(C.DATA_DIR, "labeled_anomalies.csv"))
        _LAB = {}
        for _, r in df.iterrows():
            _LAB[r["chan_id"]] = ast.literal_eval(r["anomaly_sequences"])
    return _LAB


def _labels_to_vec(n, intervals):
    y = np.zeros(n, dtype=int)
    for a, b in intervals:
        a = max(0, a); b = min(n - 1, b)
        y[a:b + 1] = 1
    return y


def load_channel(name):
    """name 形如 'SMAP:P-1'。返回 (X_train, X_test, y_test)，特征=value+cmd_*（去timestep）。"""
    _, chan = name.split(":")
    cache = os.path.join(C.DATA_DIR, f"feat_{chan}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["Xtr"], z["Xte"], z["yte"]

    tr_p = os.path.join(C.DATA_DIR, f"train_{chan}.parquet")
    te_p = os.path.join(C.DATA_DIR, f"test_{chan}.parquet")
    if not (os.path.exists(tr_p) and os.path.exists(te_p)):
        raise FileNotFoundError(f"缺少 {chan} 的 parquet，请先下载")

    Xtr = pd.read_parquet(tr_p).drop(columns=["timestep"]).values.astype(float)
    Xte = pd.read_parquet(te_p).drop(columns=["timestep"]).values.astype(float)
    yte = _labels_to_vec(len(Xte), _labels().get(chan, []))
    np.savez_compressed(cache, Xtr=Xtr, Xte=Xte, yte=yte)
    print(f"[data] {chan}: train{Xtr.shape} test{Xte.shape} d={Xtr.shape[1]} 异常点={int(yte.sum())}")
    return Xtr, Xte, yte


def available_channels():
    """从本地 parquet 文件推断可用通道，返回 ['SMAP:P-1', ...] 形式。"""
    chans = []
    for f in sorted(glob.glob(os.path.join(C.DATA_DIR, "train_*.parquet"))):
        chan = os.path.basename(f)[len("train_"):-len(".parquet")]
        chans.append("SMAP:" + chan)
    return chans


def inject_contamination(Xtr, rate, rng, d=None):
    """向训练集注入比例为 rate 的点异常（受控污染轴）。"""
    if rate <= 0:
        return Xtr.copy()
    X = Xtr.copy()
    n = len(X)
    k = int(n * rate)
    idx = rng.choice(n, k, replace=False)
    scale = X.std(axis=0).mean() + 1e-6
    X[idx] += rng.randn(k, X.shape[1]) * 4 * scale
    return X
