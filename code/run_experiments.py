# -*- coding: utf-8 -*-
"""主实验脚本（两阶段、单进程、可靠版）：
阶段1：计算并缓存所有 (算法,通道,污染率,种子) 的异常分数 -> results/scores/*.npy
阶段2：从分数缓存统一重建 results/raw_results.csv（评估含4档标签预算）
断点续跑：已存在且可加载的分数文件直接跳过。"""
import os, time, traceback
import numpy as np
import config as C
import data_utils as D
import models as M
import evaluate as E

OUT = os.path.join(C.RESULT_DIR, "raw_results.csv")
SCORE_DIR = os.path.join(C.RESULT_DIR, "scores")
os.makedirs(SCORE_DIR, exist_ok=True)
HEADER = "algo,channel,contamination,label_budget,seed,ap,roc_auc,f1_at_best,seconds\n"
TIME_FILE = os.path.join(C.RESULT_DIR, "fit_seconds.csv")


def spath(algo, chan, contam, seed):
    return os.path.join(SCORE_DIR, f"{algo}_{chan.replace(':','-')}_{contam}_{seed}.npy")


def loadable(p):
    try:
        np.load(p)
        return True
    except Exception:
        return False


def phase1():
    channels = C.CHANNELS if C.CHANNELS else D.available_channels()
    fits = len(C.ALGORITHMS) * len(channels) * len(C.CONTAMINATION_LEVELS) * C.N_SEEDS
    print(f"[phase1] 通道数 = {len(channels)}, 目标拟合数 = {fits}", flush=True)
    new_cnt, t0 = 0, time.time()
    time_rows = []
    for chan in channels:
        try:
            Xtr0, Xte, yte = D.load_channel(chan)
        except Exception as e:
            print(f"[skip] {chan}: {e}", flush=True)
            continue
        for contam in C.CONTAMINATION_LEVELS:
            for seed in range(C.SEED, C.SEED + C.N_SEEDS):
                rng = np.random.RandomState(seed)
                Xtr = D.inject_contamination(Xtr0, contam, rng)
                for algo in C.ALGORITHMS:
                    p = spath(algo, chan, contam, seed)
                    if os.path.exists(p) and loadable(p):
                        continue
                    t1 = time.time()
                    try:
                        s = M.SCORERS[algo](Xtr, Xte, seed)
                        np.save(p, s)
                        time_rows.append(f"{algo},{chan},{contam},{seed},{time.time()-t1:.3f}\n")
                        new_cnt += 1
                    except Exception:
                        with open(os.path.join(C.LOG_DIR, "errors.log"), "a") as f:
                            f.write(f"{algo},{chan},{contam},{seed}\n{traceback.format_exc()}\n")
                    if new_cnt and new_cnt % 200 == 0:
                        print(f"[phase1] 新增拟合 {new_cnt}, 用时 {(time.time()-t0)/60:.1f} min", flush=True)
    with open(TIME_FILE, "a") as f:
        f.writelines(time_rows)
    print(f"[phase1] 完成，新增 {new_cnt} 次拟合", flush=True)


def phase2():
    channels = C.CHANNELS if C.CHANNELS else D.available_channels()
    print("[phase2] 从分数缓存重建 raw_results.csv ...", flush=True)
    rows, missing = [HEADER], 0
    for chan in channels:
        try:
            _, _, yte = D.load_channel(chan)
        except Exception:
            continue
        for contam in C.CONTAMINATION_LEVELS:
            for seed in range(C.SEED, C.SEED + C.N_SEEDS):
                for algo in C.ALGORITHMS:
                    p = spath(algo, chan, contam, seed)
                    if not (os.path.exists(p) and loadable(p)):
                        missing += 1
                        continue
                    s = np.load(p)
                    for budget in C.LABEL_BUDGETS:
                        rng_e = np.random.RandomState(seed * 100 + int(budget * 100))
                        m = E.evaluate(yte, s, budget, rng_e)
                        rows.append(f"{algo},{chan},{contam},{budget},{seed},"
                                    f"{m['ap']:.6f},{m['roc_auc']:.6f},{m['f1_at_best']:.6f},0\n")
    with open(OUT, "w", newline="") as f:
        f.writelines(rows)
    print(f"[phase2] 写入 {len(rows)-1} 行；缺失分数 {missing} 组", flush=True)


if __name__ == "__main__":
    phase1()
    phase2()
    print("全部实验完成。", flush=True)
