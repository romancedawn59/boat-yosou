# -*- coding: utf-8 -*-
"""1号艇が外れたレースの率と、それをシステムで予想できるか(2026-11-05ケンさん指示)

    py -X utf8 test/analyze_lane1_miss_1105.py

材料: 案2bの台帳(7/1〜11/4・18,036R)+DB。① 1号艇が1着を外した率・複勝圏外率(月・場・グレード別)
② 案2b・M0・市場(締切前オッズ)の1号艇1着確率で「外れる」をどれだけ見分けられるか(帯ごとの較正とAUC)、
   専用モデル(1号艇の特徴+相手の強さ+カドのまくり率+外枠の前付け率で「外れる」を直接学習・月次walk-forward)との比較
③ 外れると強く予想したレースの実際、市場と案2bの見方が分かれたレースの実際。記述的な調査で事前宣言ではない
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



# ======================= 1号艇が外れたレースの率と、その予想可能性 =======================
import pickle
from sklearn.metrics import roc_auc_score

V = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
     13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山", 19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}
LED = pickle.load(open(r"Y:\マイドライブ\boat\data_raw\ledger_2b_1105.pkl", "rb"))
A_ = PERM3[:, 0]
m1 = (PERM3 == 0).any(1)
rows = []
for x in LED:
    t = x["t2b"].astype(float); act = x["act"]
    rows.append(dict(rid=x["rid"], date=x["date"], month=x["rid"][:6], p1_win=float(x["p1_2b"][0]), p1_top3=float(t[m1].sum()),
                     p1_m0=float(x["p1_m0"][0]), miss1=int(act[0] != 0), miss3=int(0 not in act[:3]), r1_is_1=int(np.argmax(x["p1_2b"]) == 0)))
L = pd.DataFrame(rows)
meta = pd.read_sql_query("SELECT race_id, venue_code, grade, race_no FROM races WHERE date>='2026-07-01'", db.connect(DB_PATH)).set_index("race_id")
L = L.join(meta, on="rid")
# 市場(締切前3連単オッズ)の1号艇1着確率
mk = {}
for rid, d in odds3.items():
    if len(d) >= 108:
        s = sum(1 / v for v in d.values()); mk[rid] = sum(1 / v for k, v in d.items() if k.startswith("1-")) / s
L["p1_mkt"] = L["rid"].map(mk)

print(f"===== ① 1号艇が外れたレースの率(7/1〜11/4・6艇完走 {len(L):,}R) =====")
print(f"1号艇が1着を外した: {L['miss1'].mean():.1%}({L['miss1'].sum():,}R) / 3着以内を外した(複勝圏外): {L['miss3'].mean():.1%}({L['miss3'].sum():,}R)")
print(f"案2bのr1が1号艇のレース {L['r1_is_1'].mean():.1%}。そのうち1号艇が1着を外した {L.loc[L['r1_is_1'] == 1, 'miss1'].mean():.1%} / r1が他艇のレースで1号艇が1着を外した {L.loc[L['r1_is_1'] == 0, 'miss1'].mean():.1%}")
print("\n[月別]"); print(L.groupby("month")[["miss1", "miss3"]].mean().T.to_string(float_format=lambda v: f"{v:.1%}"))
print("\n[場別(1着を外した率の高い順)]")
vt = L.groupby("venue_code").agg(R=("miss1", "size"), 外れ1着=("miss1", "mean"), 外れ3着内=("miss3", "mean")).sort_values("外れ1着", ascending=False)
vt.index = [V[i] for i in vt.index]
print(" / ".join(f"{v}{r['外れ1着']:.0%}" for v, r in vt.iterrows()))
print("[グレード別]"); print(L.groupby(L["grade"].fillna("一般")).agg(R=("miss1", "size"), 外れ1着=("miss1", "mean"), 外れ3着内=("miss3", "mean")).to_string(float_format=lambda v: f"{v:.1%}"))

print("\n===== ② システムは『1号艇が外れる』を予想できるか =====")
BANDS = [0, .3, .4, .5, .6, .7, 1.01]; BL = ["<30%", "30〜40", "40〜50", "50〜60", "60〜70", "70%〜"]
L["band"] = pd.cut(L["p1_win"], BANDS, labels=BL, right=False)
t = L.groupby("band", observed=True).agg(R=("miss1", "size"), 案2bの予想外れ率=("p1_win", lambda s: 1 - s.mean()), 実際に外れた=("miss1", "mean"), 複勝圏外=("miss3", "mean"))
t["予想複勝圏外"] = 1 - L.groupby("band", observed=True)["p1_top3"].mean()
print("[案2bの1号艇1着確率の帯ごと]"); print(t[["R", "案2bの予想外れ率", "実際に外れた", "予想複勝圏外", "複勝圏外"]].to_string(float_format=lambda v: f"{v:.1%}", formatters={"R": "{:,.0f}".format}))
print("\n[見分ける力(AUC: 0.5=当てずっぽう、1=完全)]")
for lab, col, y in (("1着を外す: 案2b", "p1_win", "miss1"), ("1着を外す: 今の作り方M0", "p1_m0", "miss1"), ("複勝圏外: 案2b(3着内確率)", "p1_top3", "miss3")):
    print(f"  {lab}: AUC {roc_auc_score(L[y], -L[col]):.3f}")
sub = L.dropna(subset=["p1_mkt"])
print(f"  締切前オッズがある{len(sub):,}Rで 1着を外す: 市場 {roc_auc_score(sub['miss1'], -sub['p1_mkt']):.3f} / 案2b {roc_auc_score(sub['miss1'], -sub['p1_win']):.3f} / M0 {roc_auc_score(sub['miss1'], -sub['p1_m0']):.3f}")

# 専用モデル: 「1号艇が1着を外す」を直接学習(1号艇の特徴+相手の強さ)。各月を前月末までで学習
print("\n[専用モデル(1号艇が外れるかを直接学習)との比較]")
base_cols = ["kr", "national_win_rate", "avg_st", "motor_2rate", "racer_class_ord", "form_last10_avg_st", "form_last10_win_rate", "r_w_makuri", "r_w_sashi", "c1_win_rate", "st_std10"]
df6 = df.sort_values(["race_id", "lane"]).reset_index(drop=True)
g = df6.groupby("race_id")
X1 = df6[df6["lane"] == 1].set_index("race_id")[FULL + ["date", "is_winner"]].copy()
riv = df6[df6["lane"] != 1]
for c in base_cols:
    X1[f"riv_max_{c}"] = riv.groupby("race_id")[c].max(); X1[f"riv_mean_{c}"] = riv.groupby("race_id")[c].mean()
    X1[f"d_{c}"] = X1[c] - X1[f"riv_max_{c}"]
X1["kado_makuri"] = df6[df6["lane"].isin([3, 4])].groupby("race_id")["r_w_makuri"].max()
X1["out_mae"] = df6[df6["lane"].isin([4, 5, 6])].groupby("race_id")["r_mae"].max()
X1["y"] = 1 - X1["is_winner"]
XC = [c for c in X1.columns if c not in ("date", "is_winner", "y")]
PB2 = {"objective": "binary", "metric": "auc", "verbosity": -1, "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1}
pred = {}
for start, end in [("2026-07-01", "2026-07-31"), ("2026-08-01", "2026-08-31"), ("2026-09-01", "2026-09-30"), ("2026-10-01", "2026-10-31"), ("2026-11-01", "2026-11-30")]:
    tr = X1[X1["date"] < start]; te = X1[(X1["date"] >= start) & (X1["date"] <= end)]
    if len(te) == 0:
        continue
    dates = np.sort(tr["date"].unique()); cut = dates[int(len(dates) * .85)]
    a, b = tr[tr["date"] < cut], tr[tr["date"] >= cut]
    ds = lgb.Dataset(a[XC], label=a["y"], categorical_feature=CATEGORICAL_FEATURES)
    m = lgb.train(PB2, ds, 1500, valid_sets=[lgb.Dataset(b[XC], label=b["y"], reference=ds)], callbacks=[lgb.early_stopping(50, verbose=False)])
    pred.update(dict(zip(te.index, m.predict(te[XC]))))
    imp = pd.Series(m.feature_importance("gain"), index=XC).sort_values(ascending=False)
    if start == "2026-10-01":
        print("  10月モデルの効いた材料 上位8: " + ", ".join(f"{k}" for k in imp.index[:8]))
L["p_miss_dedicated"] = L["rid"].map(pred)
sub2 = L.dropna(subset=["p_miss_dedicated"])
print(f"  1着を外す AUC({len(sub2):,}R): 専用モデル {roc_auc_score(sub2['miss1'], sub2['p_miss_dedicated']):.3f} / 案2b {roc_auc_score(sub2['miss1'], -sub2['p1_win']):.3f}")
sub3 = sub2.dropna(subset=["p1_mkt"])
print(f"  締切前オッズがある{len(sub3):,}R: 専用モデル {roc_auc_score(sub3['miss1'], sub3['p_miss_dedicated']):.3f} / 案2b {roc_auc_score(sub3['miss1'], -sub3['p1_win']):.3f} / 市場 {roc_auc_score(sub3['miss1'], -sub3['p1_mkt']):.3f}")

print("\n===== ③ 『外れる』と強く予想したレースの中身 =====")
for thr in (.5, .6, .7):
    s = L[L["p_miss_dedicated"] >= thr]
    print(f"  専用モデルの外れ確率{thr:.0%}以上: {len(s):,}R({len(s) / len(L):.1%}) 実際に1着を外した {s['miss1'].mean():.1%} / 複勝圏外 {s['miss3'].mean():.1%}")
s = L[L["p1_win"] < .3]
print(f"  案2bの1号艇1着確率30%未満: {len(s):,}R({len(s) / len(L):.1%}) 実際に外した {s['miss1'].mean():.1%} / 複勝圏外 {s['miss3'].mean():.1%}")
s = L[L["p1_win"] >= .7]
print(f"  案2bの1号艇1着確率70%以上: {len(s):,}R({len(s) / len(L):.1%}) 実際に外した {s['miss1'].mean():.1%} / 複勝圏外 {s['miss3'].mean():.1%}")
print("\n[市場と案2bの見方が分かれたレース(締切前オッズあり)]")
sub = L.dropna(subset=["p1_mkt"]).copy()
sub["diff"] = sub["p1_win"] - sub["p1_mkt"]
for lab, s in (("案2bが市場より1号艇に強気(+10pt以上)", sub[sub["diff"] >= .10]), ("案2bが市場より1号艇に弱気(−10pt以下)", sub[sub["diff"] <= -.10]), ("ほぼ同じ(±5pt以内)", sub[sub["diff"].abs() <= .05])):
    print(f"  {lab}: {len(s):,}R 案2b{s['p1_win'].mean():.1%} 市場{s['p1_mkt'].mean():.1%} → 実際の1号艇1着 {1 - s['miss1'].mean():.1%}")
L.to_pickle(r"Y:\マイドライブ\boat\data_raw\lane1_miss_1105.pkl")
