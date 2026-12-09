# -*- coding: utf-8 -*-
"""全局配置：所有可调参数集中在此文件顶部。"""
import os

# ---------------- 路径 ----------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")          # 原始 + 预处理数据
RESULT_DIR = os.path.join(BASE_DIR, "results")       # 实验结果 CSV
FIG_DIR    = os.path.join(BASE_DIR, "figures")       # 论文用图
LOG_DIR    = os.path.join(BASE_DIR, "logs")          # 运行日志
for d in (DATA_DIR, RESULT_DIR, FIG_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)

# ---------------- 随机性 ----------------
SEED = 42
N_SEEDS = 10            # 每组实验重复种子数（>=10，满足方案要求）

# ---------------- 数据集 ----------------
# NASA Telemanom SMAP/MSL：GitHub 镜像（kh4l3d 整理版，含 train/test npy + labels）
SMAP_MSL_BASE = "https://raw.githubusercontent.com/kh4l3d/Telemanom-Extended/main/data"
# 备用镜像
SMAP_MSL_ALT  = "https://raw.githubusercontent.com/tunguz/tabular-benchmark/main"

# 选用的通道（来自官方 labeled_anomalies.csv，确保每个都含真实异常标注；共18个实体）
CHANNELS = [
    "SMAP:P-1", "SMAP:P-2", "SMAP:E-1", "SMAP:E-2", "SMAP:E-13",
    "SMAP:D-1", "SMAP:A-1", "SMAP:S-1", "SMAP:T-1", "SMAP:T-2",
    "MSL:C-1", "MSL:C-2", "MSL:M-1", "MSL:M-2", "MSL:T-3",
    "MSL:S-1", "MSL:P-10", "MSL:T-12",
]  # 18 个实体（独立时间序列）

# ---------------- 控制变量 ----------------
# 轴1：训练污染率（向训练集注入的异常比例）
CONTAMINATION_LEVELS = [0.0, 0.01, 0.05, 0.10]
# 轴2：标签预算（用于阈值校准/微调的已标注异常点比例）
LABEL_BUDGETS = [0.0, 0.05, 0.20, 1.0]   # 0=完全无监督阈值，1=全部标签可用（上界参考）

# ---------------- 算法 ----------------
ALGORITHMS = [
    "iforest",   # Isolation Forest
    "lof",       # Local Outlier Factor (novelty)
    "ocsvm",     # One-Class SVM
    "pca",       # PCA reconstruction
    "hbos",      # Histogram-based (pyod-style, 自实现轻量版)
    "ecod",      # ECOD (自实现轻量版)
    "ae",        # 小型自编码器 (numpy 实现, CPU)
    "knn",       # kNN distance
    "mcd",       # Robust covariance (EllipticEnvelope)
    "zscore",    # 移动 Z-score 基线
]

# ---------------- 评估 ----------------
METRICS = ["ap", "roc_auc", "f1_at_best"]   # AP=AUC-PR 主指标
POINT_ADJUST = False   # 主分析不用 point-adjustment；敏感性分析中对比

# ---------------- 计算控制 ----------------
N_JOBS = -1            # sklearn 并行
AE_EPOCHS = 60         # 自编码器训练轮数（CPU 可承受）
LOG_EVERY = 1          # 每个实体打印一次进度
