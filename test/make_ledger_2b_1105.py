# -*- coding: utf-8 -*-
"""案2b(条件付き連鎖)とM0の着順確率(3連単120通り)を月次walk-forwardで作り台帳に保存する(2026-11-05)

    py -X utf8 test/make_ledger_2b_1105.py

各月を前月末までで学習(7月は6月末まで、11月は10月末まで)。出力 data_raw/ledger_2b_1105.pkl
買い方の検証(sim_2b_r4_tickets_1105.py)の材料。モデルの作りは sim_2b_tickets_1101.py と同一
"""
import sys
from collections import defaultdict
from itertools import permutations

import numpy as np
import pandas as pd

sys.path.insert(0, r"Y:\マイドライブ\boat\src")
import db  # noqa: E402
import lightgbm as lgb  # noqa: E402
from config import DB_PATH  # noqa: E402
from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, build_training_set  # noqa: E402
from predictors import LAMBDA2, LAMBDA3  # noqa: E402

BLOCKS = [("2026-07-01", "2026-07-31", "主検証"), ("2026-08-01", "2026-08-31", "主検証"), ("2026-09-01", "2026-09-14", "主検証"),
          ("2026-09-15", "2026-10-31", "参考(既見)"), ("2026-11-01", "2026-11-30", "前向き確認")]
LAMS = np.round(np.arange(0, 1.01, 0.1), 1)
rng = np.random.default_rng(20261101)
pd.set_option("display.width", 220)

print("データ準備中...", flush=True)
conn = db.connect(DB_PATH)
df = build_training_set(conn)
hist = pd.read_sql_query("""
    SELECT r.date, r.race_id, e.reg_no, e.lane, res.course, res.arrival_order, res.st_time, r.winning_technique_number AS tech
    FROM entries e JOIN races r ON r.race_id = e.race_id
    JOIN results res ON res.race_id = e.race_id AND res.lane = e.lane""", conn)
odds3 = defaultdict(dict)
for rid, cb, o in conn.execute("SELECT race_id, combination, odds FROM odds WHERE bet_type='3連単' AND odds>0 AND fetched_at!='final-backfill' AND race_id>='20260701'"):
    odds3[rid][cb] = o
conn.close()

# ---- 展開の特徴量(前日までの累積・sim_tenkai_position_models_1101.py と同一) ----
h = hist.dropna(subset=["reg_no"]).copy()
h["reg_no"] = h["reg_no"].astype(int)
h["start"] = h["arrival_order"].notna().astype(int)
h["win"] = (h["arrival_order"] == 1).astype(int)
for t, nm in ((2, "sashi"), (3, "makuri"), (4, "mz")):
    h[f"w_{nm}"] = ((h["arrival_order"] == 1) & (h["tech"] == t)).astype(int)
h["c1"] = (h["course"] == 1).astype(int)
h["c1_win"] = ((h["course"] == 1) & (h["arrival_order"] == 1)).astype(int)
h["c1_top3"] = ((h["course"] == 1) & (h["arrival_order"] <= 3)).astype(int)
h["mae"] = (h["course"].notna() & (h["course"] < h["lane"])).astype(int)
CNT = ["start", "win", "w_sashi", "w_makuri", "w_mz", "c1", "c1_win", "c1_top3", "mae"]
cum = h.groupby(["reg_no", "date"])[CNT].sum().groupby(level=0).cumsum().groupby(level=0).shift(1).fillna(0)
h = h.sort_values(["reg_no", "date", "race_id"])
h["st_std"] = h.groupby("reg_no")["st_time"].transform(lambda s: s.rolling(10, min_periods=3).std())
cum["st_std10"] = h.groupby(["reg_no", "date"])["st_std"].last().groupby(level=0).shift(1)
pri = h[h["date"] < "2026-07-01"][CNT].sum()   # 平滑化の事前値は主検証より前だけで決める
K = 20
sty = pd.DataFrame(index=cum.index)
for nm in ("w_sashi", "w_makuri", "w_mz", "mae"):
    sty[f"r_{nm}"] = (cum[nm] + K * pri[nm] / pri["start"]) / (cum["start"] + K)
sty["c1_win_rate"] = (cum["c1_win"] + K * pri["c1_win"] / pri["c1"]) / (cum["c1"] + K)
sty["c1_top3_rate"] = (cum["c1_top3"] + K * pri["c1_top3"] / pri["c1"]) / (cum["c1"] + K)
sty["st_std10"] = cum["st_std10"]
sty["n_hist"] = np.log1p(cum["start"])
STY = list(sty.columns)
df = df.merge(sty.reset_index(), on=["reg_no", "date"], how="left")
g = df.groupby("race_id")["arrival_order"].agg(["count", "nunique", "max"])
good = g[(g["count"] == 6) & (g["nunique"] == 6) & (g["max"] == 6)].index
df = df[df["race_id"].isin(good)].sort_values(["race_id", "lane"]).reset_index(drop=True)
df["pos"] = (df["arrival_order"] - 1).astype(int)
BASE = list(FEATURE_COLUMNS); FULL = BASE + STY
DIFF = ["national_win_rate", "kr", "avg_st", "motor_2rate", "racer_class_ord", "form_last10_avg_st", "r_w_makuri", "r_w_sashi"]
C2 = FULL + ["w_lane", "w_kr", "w_national_win_rate"] + [f"w_d_{x}" for x in DIFF]
C3 = C2 + ["s_lane", "s_kr"] + [f"s_d_{x}" for x in DIFF]
PB = {"objective": "binary", "metric": "binary_logloss", "verbosity": -1, "learning_rate": 0.05, "num_leaves": 31}
PERM3 = np.array(list(permutations(range(6), 3)))
IDX3 = {tuple(p): i for i, p in enumerate(PERM3)}
MASK1 = [PERM3[:, 0] == a for a in range(6)]
MASK2 = [[(PERM3[:, 0] == a) & (PERM3[:, 1] == b) for b in range(6)] for a in range(6)]


def fit(d, cols, label):
    dates = np.sort(d["date"].unique()); cut = dates[int(len(dates) * .85)]
    a, b = d[d["date"] < cut], d[d["date"] >= cut]
    ds = lgb.Dataset(a[cols], label=a[label], categorical_feature=CATEGORICAL_FEATURES)
    return lgb.train(PB, ds, 1000, valid_sets=[lgb.Dataset(b[cols], label=b[label], reference=ds)],
                     callbacks=[lgb.early_stopping(30, verbose=False)])


def add_cond(d, cond, pre):
    c = cond.rename(columns={"lane": f"{pre}lane", **{x: f"{pre}{x}" for x in DIFF}})
    out = d.merge(c, on="race_id")
    for x in DIFF:
        out[f"{pre}d_{x}"] = out[x] - out[f"{pre}{x}"]
    return out


def tri_harville(p):
    p2, p3 = p ** LAMBDA2, p ** LAMBDA3
    a, b, c = PERM3.T
    v = p[a] * p2[b] / (p2.sum() - p2[a]) * p3[c] / (p3.sum() - p3[a] - p3[b])
    return v / v.sum()


def ll3(tri, act):
    a, b, c = act
    pa = tri[MASK1[a]].sum(); pab = tri[MASK2[a][b]].sum(); pabc = tri[IDX3[(a, b, c)]]
    return np.array([-np.log(max(pa, 1e-9)), -np.log(max(pab / pa, 1e-9)), -np.log(max(pabc / pab, 1e-9))])



# ---- 案2bの着順確率(120通り)を月次walk-forwardで作り、台帳として保存 ----
import pickle

OUT = r"Y:\マイドライブ\boat\data_raw\ledger_2b_1105.pkl"
LBLOCKS = [("2026-07-01", "2026-07-31"), ("2026-08-01", "2026-08-31"), ("2026-09-01", "2026-09-30"), ("2026-10-01", "2026-10-31"), ("2026-11-01", "2026-11-30")]
A_, B_, C_ = PERM3.T
ledger = []
for start, end in LBLOCKS:
    te = df[(df["date"] >= start) & (df["date"] <= end)].sort_values(["race_id", "lane"]).reset_index(drop=True)
    tr = df[df["date"] < start]
    rids = te["race_id"].values[::6]; n = len(rids)
    if n == 0:
        continue
    print(f"[{start}〜{end}] 学習〜{tr['date'].max()} / 対象 {n:,}R 学習中...", flush=True)
    p_m0 = fit(tr, BASE, "is_winner").predict(te[BASE]).reshape(n, 6)
    p_full = fit(tr, FULL, "is_winner").predict(te[FULL]).reshape(n, 6)
    W = tr[tr["pos"] == 0][["race_id", "lane"] + DIFF]; S = tr[tr["pos"] == 1][["race_id", "lane"] + DIFF]
    T2 = add_cond(tr[tr["pos"] != 0], W, "w_"); T2["y"] = (T2["pos"] == 1).astype(int)
    m2 = fit(T2, C2, "y")
    T3 = add_cond(add_cond(tr[tr["pos"] > 1], W, "w_"), S, "s_"); T3["y"] = (T3["pos"] == 2).astype(int)
    m3 = fit(T3, C3, "y")
    del T2, T3
    ridx = {r: i for i, r in enumerate(rids)}
    P2 = np.zeros((n, 6, 6)); P3 = np.zeros((n, 6, 6, 6))
    for s in range(0, n, 800):
        chunk = te[te["race_id"].isin(rids[s:s + 800])]
        base_c = chunk[["race_id", "lane"] + DIFF]
        f2 = add_cond(chunk, base_c, "w_"); f2 = f2[f2["lane"] != f2["w_lane"]]
        for rid, a, b, v in zip(f2["race_id"], f2["w_lane"], f2["lane"], m2.predict(f2[C2])):
            P2[ridx[rid], a - 1, b - 1] = v
        f3 = add_cond(add_cond(chunk, base_c, "w_"), base_c, "s_")
        f3 = f3[(f3["lane"] != f3["w_lane"]) & (f3["lane"] != f3["s_lane"]) & (f3["w_lane"] != f3["s_lane"])]
        for rid, a, b, c, v in zip(f3["race_id"], f3["w_lane"], f3["s_lane"], f3["lane"], m3.predict(f3[C3])):
            P3[ridx[rid], a - 1, b - 1, c - 1] = v
    pos = te["pos"].values.reshape(n, 6)
    for i, rid in enumerate(rids):
        pf = p_full[i] / p_full[i].sum()
        p2 = P2[i] / P2[i].sum(axis=1, keepdims=True).clip(1e-12)
        p3 = P3[i] / P3[i].sum(axis=2, keepdims=True).clip(1e-12)
        t2b = pf[A_] * p2[A_, B_] * p3[A_, B_, C_]; t2b = t2b / t2b.sum()
        pm0 = p_m0[i] / p_m0[i].sum()
        act = [int(np.where(pos[i] == k)[0][0]) for k in range(6)]   # 1〜6着の艇(0始まり)
        ledger.append(dict(rid=rid, date=te["date"].values[i * 6], t2b=t2b.astype(np.float32), p1_2b=pf.astype(np.float32),
                           tm0=tri_harville(pm0).astype(np.float32), p1_m0=pm0.astype(np.float32), act=act))
    print(f"  完了(累計{len(ledger):,}R)", flush=True)
pickle.dump(ledger, open(OUT, "wb"))
print("保存:", OUT, len(ledger))
