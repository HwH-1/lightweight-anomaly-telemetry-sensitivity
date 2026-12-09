# -*- coding: utf-8 -*-
"""10 个轻量级异常检测算法的统一接口。score(Xtr, Xte) -> 每个测试点的异常分数（越大越异常）。"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, KNeighborsClassifier
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler
import config as C


def _std_fit(Xtr, Xte):
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def score_iforest(Xtr, Xte, seed):
    Xtr, Xte = _std_fit(Xtr, Xte)
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=C.N_JOBS,
                        contamination="auto").fit(Xtr)
    return -m.score_samples(Xte)


def score_lof(Xtr, Xte, seed):
    Xtr, Xte = _std_fit(Xtr, Xte)
    m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=C.N_JOBS).fit(Xtr)
    return -m.score_samples(Xte)


def score_ocsvm(Xtr, Xte, seed):
    Xtr, Xte = _std_fit(Xtr, Xte)
    m = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Xtr)
    return -m.score_samples(Xte)


def score_pca(Xtr, Xte, seed):
    Xtr, Xte = _std_fit(Xtr, Xte)
    d = Xtr.shape[1]
    k = max(1, d // 2)
    p = PCA(n_components=k, random_state=seed).fit(Xtr)
    rec = p.inverse_transform(p.transform(Xte))
    return ((Xte - rec) ** 2).sum(axis=1)


def score_hbos(Xtr, Xte, seed, bins=20):
    Xtr, Xte = _std_fit(Xtr, Xte)
    d = Xtr.shape[1]
    s = np.zeros(len(Xte))
    for j in range(d):
        hist, edges = np.histogram(Xtr[:, j], bins=bins, density=True)
        hist = hist + 1e-9
        idx = np.clip(np.digitize(Xte[:, j], edges) - 1, 0, bins - 1)
        s += -np.log(hist[idx])
    return s


def score_ecod(Xtr, Xte, seed):
    Xtr, Xte = _std_fit(Xtr, Xte)
    d = Xtr.shape[1]
    s = np.zeros(len(Xte))
    for j in range(d):
        col = np.sort(Xtr[:, j])
        cdf = np.searchsorted(col, Xte[:, j], side="right") / len(col)
        cdf = np.clip(cdf, 1e-9, 1 - 1e-9)
        s += -np.log(np.minimum(cdf, 1 - cdf))
    return s


def score_knn(Xtr, Xte, seed, k=5):
    Xtr, Xte = _std_fit(Xtr, Xte)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k, n_jobs=C.N_JOBS).fit(Xtr)
    dist, _ = nn.kneighbors(Xte)
    return dist.mean(axis=1)


def score_mcd(Xtr, Xte, seed):
    """稳健马氏距离：优先 MCD(EllipticEnvelope, support_fraction=0.9)，失败回退收缩协方差。"""
    Xtr, Xte = _std_fit(Xtr, Xte)
    try:
        m = EllipticEnvelope(contamination=0.05, support_fraction=0.9,
                             random_state=seed).fit(Xtr)
        return -m.score_samples(Xte)
    except Exception:
        from sklearn.covariance import ShrunkCovariance
        m = ShrunkCovariance().fit(Xtr)
        return m.mahalanobis(Xte)


def score_ae(Xtr, Xte, seed):
    """极小自编码器（纯 numpy，CPU）：d -> h -> d，重构误差。"""
    Xtr, Xte = _std_fit(Xtr, Xte)
    rng = np.random.RandomState(seed)
    d = Xtr.shape[1]; h = max(2, d // 2)
    W1 = rng.randn(d, h) * 0.1; b1 = np.zeros(h)
    W2 = rng.randn(h, d) * 0.1; b2 = np.zeros(d)
    lr = 0.01
    n = len(Xtr)
    for ep in range(C.AE_EPOCHS):
        # 全批量梯度下降
        z = np.tanh(Xtr @ W1 + b1)
        out = z @ W2 + b2
        err = out - Xtr
        gW2 = z.T @ err / n; gb2 = err.mean(0)
        dz = (err @ W2.T) * (1 - z ** 2)
        gW1 = Xtr.T @ dz / n; gb1 = dz.mean(0)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    rec = np.tanh(Xte @ W1 + b1) @ W2 + b2
    return ((Xte - rec) ** 2).sum(axis=1)


def score_zscore(Xtr, Xte, seed, win=50):
    """滑动窗口 Z-score 基线（单变量取平均维度）。"""
    Xtr, Xte = _std_fit(Xtr, Xte)
    x = Xte.mean(axis=1)
    s = np.zeros(len(x))
    for i in range(len(x)):
        lo = max(0, i - win)
        ref = x[lo:i + 1]
        mu, sd = ref.mean(), ref.std() + 1e-6
        s[i] = abs(x[i] - mu) / sd
    return s


SCORERS = {
    "iforest": score_iforest, "lof": score_lof, "ocsvm": score_ocsvm,
    "pca": score_pca, "hbos": score_hbos, "ecod": score_ecod,
    "ae": score_ae, "knn": score_knn, "mcd": score_mcd, "zscore": score_zscore,
}
