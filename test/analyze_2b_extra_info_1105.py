# -*- coding: utf-8 -*-
"""案2bが市場と違って持っている情報の中身(2026-11-05ケンさん「詳細が知りたい」)

    py -X utf8 test/analyze_2b_extra_info_1105.py

材料: 案2bの台帳(7/1〜11/4)のうち締切前3連単オッズが108通り以上ある約6,300R。
① 市場の確率の上に案2bを足すと1着・3着内の説明力がどれだけ増えるか(M0と比較) ② 見方が割れた艇の実際はどちら寄りか(枠別も)
③ ずれがどの材料と結びついているか・市場が取りこぼしている材料 ④ 案2bの情報は締切前→確定のオッズの動き(遅れて入る票)を先取りしているか
記述的な調査で事前宣言ではない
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



# ======================= 案2bが市場と違って持っている情報の中身 =======================
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

IDX3 = {tuple(p): i for i, p in enumerate(PERM3)}
TOP3 = [(PERM3 == k).any(1) for k in range(6)]
LED = pickle.load(open(r"Y:\マイドライブ\boat\data_raw\ledger_2b_1105.pkl", "rb"))
pay3 = {}
conn = db.connect(DB_PATH)
for rid, cb, a in conn.execute("SELECT race_id, combination, amount_yen FROM payouts WHERE race_id>='20260701' AND bet_type='3連単'"):
    pay3[rid] = (cb, a or 0)
conn.close()


def market_vec(d):
    q = np.zeros(120)
    for cb, o in d.items():
        a, b, c = (int(x) - 1 for x in cb.split("-")); q[IDX3[(a, b, c)]] = 1 / o
    return q / q.sum()


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


rows = []; race_rows = []
for x in LED:
    rid = x["rid"]
    if rid not in odds3 or len(odds3[rid]) < 108:
        continue
    q = market_vec(odds3[rid]); t = x["t2b"].astype(float); act = x["act"]; tm0 = x["tm0"].astype(float)
    q1 = np.array([q[PERM3[:, 0] == k].sum() for k in range(6)]); p1 = x["p1_2b"].astype(float); m01 = x["p1_m0"].astype(float)
    q3 = np.array([q[TOP3[k]].sum() for k in range(6)]); p3 = np.array([t[TOP3[k]].sum() for k in range(6)]); m03 = np.array([tm0[TOP3[k]].sum() for k in range(6)])
    for k in range(6):
        rows.append(dict(rid=rid, lane=k + 1, date=x["date"], q1=q1[k], p1=p1[k], m01=m01[k], q3=q3[k], p3=p3[k], m03=m03[k], win=int(act[0] == k), top3=int(k in act[:3])))
    cb, amt = pay3.get(rid, (None, 0))
    key = tuple(a for a in act[:3])
    pre = odds3[rid].get("-".join(str(a + 1) for a in key))
    race_rows.append(dict(rid=rid, date=x["date"], q_act=q[IDX3[key]], t_act=t[IDX3[key]], odds_pre=pre, odds_fin=amt / 100 if amt else np.nan,
                          q1_act=q1[act[0]], p1_act=p1[act[0]], q2_act=q[(PERM3[:, 0] == act[0]) & (PERM3[:, 1] == act[1])].sum() / q1[act[0]],
                          p2_act=t[(PERM3[:, 0] == act[0]) & (PERM3[:, 1] == act[1])].sum() / p1[act[0]]))
B = pd.DataFrame(rows); R = pd.DataFrame(race_rows)
print(f"対象 {R['rid'].nunique():,}R(締切前3連単オッズが108通り以上)・{len(B):,}艇")

print("\n===== ① 市場の上に案2bを足すと、どの着で説明力が増えるか(ロジスティック回帰・交差検証なしの記述) =====")
for lab, qc, pc, mc, y in (("1着", "q1", "p1", "m01", "win"), ("3着内", "q3", "p3", "m03", "top3")):
    X_q = logit(B[[qc]].values); X_qp = np.c_[logit(B[qc]), logit(B[pc])]; X_qm = np.c_[logit(B[qc]), logit(B[mc])]
    yv = B[y].values
    out = {}
    for name, X in (("市場だけ", X_q), ("市場+案2b", X_qp), ("市場+M0", X_qm), ("案2bだけ", logit(B[[pc]].values))):
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(X, yv); out[name] = (log_loss(yv, lr.predict_proba(X)[:, 1]), lr.coef_[0])
    print(f"  {lab}: log-loss 市場だけ{out['市場だけ'][0]:.4f} / 市場+M0 {out['市場+M0'][0]:.4f}(改善{out['市場だけ'][0] - out['市場+M0'][0]:.4f}) / 市場+案2b {out['市場+案2b'][0]:.4f}(改善{out['市場だけ'][0] - out['市場+案2b'][0]:.4f}) / 案2bだけ{out['案2bだけ'][0]:.4f}")
    w = out["市場+案2b"][1]
    print(f"     市場+案2bの重み: 市場{w[0]:.2f} 案2b{w[1]:.2f}(合計{w.sum():.2f}。案2bの重みが市場に対してどれだけ使われるか)")

print("\n===== ② 案2bと市場の見方が割れたとき、実際はどちら寄りか(1着・艇ごと) =====")
B["d1"] = B["p1"] - B["q1"]
g = pd.cut(B["d1"], [-1, -.15, -.10, -.05, -.02, .02, .05, .10, .15, 1], labels=["−15以下", "−15〜−10", "−10〜−5", "−5〜−2", "±2", "+2〜5", "+5〜10", "+10〜15", "+15以上"])
t = B.groupby(g, observed=True).agg(艇数=("win", "size"), 市場=("q1", "mean"), 案2b=("p1", "mean"), 実際=("win", "mean"))
t["実際−市場"] = t["実際"] - t["市場"]; t["実際−案2b"] = t["実際"] - t["案2b"]
print(t.to_string(float_format=lambda v: f"{v:+.1%}" if abs(v) < 1 else f"{v:,.0f}"))
print("  (実際−市場が差と同じ向きなら、市場がその艇を読み違えており案2bが正しい方向。絶対値が小さい方が近い)")
print("[枠別: 案2bが市場より5pt以上高く見た艇の実際]")
s = B[B["d1"] >= .05]
print("  " + " / ".join(f"{int(l)}号艇 {len(g)}艇 市場{g['q1'].mean():.1%} 案2b{g['p1'].mean():.1%} 実際{g['win'].mean():.1%}" for l, g in s.groupby("lane")))
s = B[B["d1"] <= -.05]
print("[枠別: 案2bが市場より5pt以上低く見た艇の実際]")
print("  " + " / ".join(f"{int(l)}号艇 {len(g)}艇 市場{g['q1'].mean():.1%} 案2b{g['p1'].mean():.1%} 実際{g['win'].mean():.1%}" for l, g in s.groupby("lane")))

print("\n===== ③ 違いの正体: 案2bと市場のずれ(ロジット差)は、どの材料と結びついているか =====")
feat = df[df["race_id"].isin(B["rid"])][["race_id", "lane"] + [c for c in FULL if c != "lane"]].copy()
B2 = B.merge(feat, on=["race_id", "lane"], how="left") if "race_id" in B.columns else B.rename(columns={"rid": "race_id"}).merge(feat, on=["race_id", "lane"], how="left")
B2["dl"] = logit(B2["p1"]) - logit(B2["q1"])
B2["resid_mkt"] = B2["win"] - B2["q1"]
cand = [c for c in FULL if c not in CATEGORICAL_FEATURES and B2[c].nunique() > 5]
res = []
for c in cand:
    v = B2[c].astype(float)
    if v.std() == 0:
        continue
    z = (v - v.mean()) / v.std()
    # (a) ずれとの相関 (b) 市場の残差(実際−市場)との相関 = 市場が取りこぼしている情報
    res.append(dict(材料=c, ずれとの相関=np.corrcoef(z.fillna(0), B2["dl"])[0, 1], 市場の残差との相関=np.corrcoef(z.fillna(0), B2["resid_mkt"])[0, 1]))
T = pd.DataFrame(res)
print("[案2bが市場より高く評価する艇の特徴(ずれとの相関が大きい順・上位12)]")
print(T.sort_values("ずれとの相関", ascending=False).head(12).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
print("[市場が取りこぼしている材料(市場の残差との相関の絶対値が大きい順・上位12)。案2bのずれと同じ符号なら案2bはそれを使えている]")
T["abs"] = T["市場の残差との相関"].abs()
print(T.sort_values("abs", ascending=False).head(12).drop(columns="abs").to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
print("[市場の上に1つずつ材料を足したときのlog-loss改善(1着・大きい順・上位10)]")
base = log_loss(B2["win"], LogisticRegression(C=1e6, max_iter=1000).fit(logit(B2[["q1"]].values), B2["win"]).predict_proba(logit(B2[["q1"]].values))[:, 1])
imp = []
for c in cand:
    v = B2[c].astype(float).fillna(B2[c].astype(float).median()); z = ((v - v.mean()) / (v.std() + 1e-9)).values
    X = np.c_[logit(B2["q1"]), z, z * logit(B2["q1"])]
    ll = log_loss(B2["win"], LogisticRegression(C=1e6, max_iter=2000).fit(X, B2["win"]).predict_proba(X)[:, 1])
    imp.append((base - ll, c))
imp.sort(reverse=True)
print("  " + " / ".join(f"{c} {v * 1e4:.1f}" for v, c in imp[:10]) + "  (単位: log-loss×10⁻⁴。市場+案2b全体の改善と比べる)")

print("\n===== ④ 案2bの情報は『締切前→確定のオッズの動き』を先取りしているか =====")
R2 = R.dropna(subset=["odds_pre", "odds_fin"]).copy()
R2["move"] = np.log(R2["odds_fin"] / R2["odds_pre"])      # 負なら的中組のオッズが締切までに下がった(票が集まった)
R2["d"] = logit(R2["t_act"]) - logit(R2["q_act"])          # 案2bが的中組を市場より高く見ていたか
g = pd.qcut(R2["d"], 5, labels=["案2bが市場より低く見た", "やや低い", "同じくらい", "やや高い", "案2bが市場より高く見た"])
t = R2.groupby(g, observed=True).agg(R=("move", "size"), 締切前オッズ中央値=("odds_pre", "median"), 確定オッズ中央値=("odds_fin", "median"), オッズの動き=("move", "mean"))
t["オッズの動き"] = np.exp(t["オッズの動き"]) - 1
print("[的中した3連単の組について]"); print(t.to_string(float_format=lambda v: f"{v:+.1%}" if abs(v) < 2 else f"{v:,.1f}", formatters={"R": "{:,.0f}".format}))
print("  (案2bが市場より高く見た組ほど締切までにオッズが下がっていれば、案2bの情報は『遅れて入る票』と同じ向き=締切前の市場がまだ織り込んでいない情報)")
print("\n[1着の艇と2着の艇、どちらで案2bの情報が効いているか(的中した艇の確率の対数差)]")
for lab, pc, qc in (("1着の艇", "p1_act", "q1_act"), ("2着の艇(1着を条件)", "p2_act", "q2_act")):
    d = np.log(np.clip(R[pc], 1e-6, 1)) - np.log(np.clip(R[qc], 1e-6, 1))
    print(f"  {lab}: 案2bの確率が市場より高かったレース {(d > 0).mean():.1%} / 対数差の平均 {d.mean():+.4f}(正なら案2bが実際の着順に高い確率をつけていた)")
