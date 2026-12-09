# -*- coding: utf-8 -*-
"""评估模块：AP(=AUC-PR 主指标)、ROC-AUC、best-F1；标签预算用于阈值校准。"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve


def best_f1(y, s, budget=0.0, rng=None):
    """在标签预算内选阈值得到 F1。budget=0 时用无监督默认（分数 top-k，k=异常先验未知->用95分位）。"""
    n = len(y)
    if budget >= 1.0:
        # 全标签（上界参考）
        p, r, th = precision_recall_curve(y, s)
        f1 = 2 * p * r / (p + r + 1e-9)
        return float(f1.max())
    if budget <= 0.0:
        thr = np.quantile(s, 0.95)
        pred = (s >= thr).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        return float(2 * tp / (2 * tp + fp + fn + 1e-9))
    # 部分标签：仅用 budget 比例的异常点 + 等量正常点校准阈值
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    k = max(1, int(len(pos) * budget))
    sel_pos = rng.choice(pos, min(k, len(pos)), replace=False)
    sel_neg = rng.choice(neg, min(k, len(neg)), replace=False)
    sel = np.concatenate([sel_pos, sel_neg])
    p, r, th = precision_recall_curve(y[sel], s[sel])
    f1 = 2 * p * r / (p + r + 1e-9)
    thr = th[np.argmax(f1)] if len(th) else np.median(s)
    pred = (s >= thr).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    return float(2 * tp / (2 * tp + fp + fn + 1e-9))


def evaluate(y, s, budget, rng):
    out = {}
    out["ap"] = float(average_precision_score(y, s))
    out["roc_auc"] = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    out["f1_at_best"] = best_f1(y, s, budget=budget, rng=rng)
    return out
