# -*- coding: utf-8 -*-
"""事前宣言(2026-11-05・結果を見る前に固定し、実行前にコミットする)
案3 = スタートを引いて展開するモンテカルロ・レースシミュレーション

    py -X utf8 test/prereg_a3_start_mc_1105.py

■ 新しい視点: これまでの案(本番・案2b)はレース前の数字から着順を直接当てる「分類」だった。案3はレースを
   「スタート(進入コース・ST)が決まる → その並びから1着が決まる」の2段で考え、スタートを乱数で何度も引いて展開を平均する
   1. スタートの引き方(レースごとにN=40回)
      ST   = 正規分布(平均=直近10走の平均ST(無ければ当期平均ST)、ばらつき=直近10走のSTの標準偏差(無ければ全体の中央値)。0.015〜0.12に制限)
             STが0未満ならフライングとして、その回はその艇の1着なし
      進入 = 4〜6号艇が前付け率(前日までの履歴)に従って前付けし、前付け艇は内から順にコース1..m、残りは枠順を保って後ろへ
   2. 展開モデル = 「実際の進入コース・ST」を特徴量に加えた1着LightGBM(本番33項目+展開8項目+スタート6項目:
      コース・枠からのずれ・ST・レース内ST順位・最速との差・内側の最速との差)。過去レースの実際のスタートで学習する
   3. 引いた40通りのスタートで展開モデルを回し、1着確率を平均する(=案3)。引きごとの1着確率の揺れ(標準偏差)を「変動幅」として記録する
   4. 2着・3着は案2bの条件付きモデル(台帳の120通りから復元)をそのまま使い、1着確率だけを案3に置き換える(比較を1段目の違いだけにする)
   対照 = 案2b(台帳)。中間 = 案3e(スタートを引かず平均ST・枠なりで1回だけ展開モデルを回す。乱数で引く効果を分けるため)
■ データ: 7/1〜11/4の全レース(6艇完走・台帳と同じ18,036R)。各月を前月末までで学習(月次walk-forward)
■ 物差し: 単勝1点・2連複1点・3連複1点・3連単5点の的中率、1着log-loss、順位相関(1着確率順と実際の着順のスピアマン)。
   差はレースごとの対の差、95%区間はブートストラップ2,000回
■ 合格(全期間で判定)
   A 1着log-lossが案2bより有意に改善(区間が0より上)
   B 4つの的中率のうち1つ以上が有意に上がり、どれも有意に下がらない
   AとB両方で合格なら「採用候補」。片方なら「改良して再検証」。変動幅の分析は記述的(判定に使わない)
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



# ======================= 案3 本体 =======================
import pickle
from scipy.stats import spearmanr

rng = np.random.default_rng(20261105)
N_DRAW = 40
LED = {x["rid"]: x for x in pickle.load(open(r"Y:\マイドライブ\boat\data_raw\ledger_2b_1105.pkl", "rb"))}
LBLOCKS = [("2026-07-01", "2026-07-31"), ("2026-08-01", "2026-08-31"), ("2026-09-01", "2026-09-30"), ("2026-10-01", "2026-10-31"), ("2026-11-01", "2026-11-30")]
A_, B_, C_ = PERM3.T

# 実際の進入コース・STを学習用に付ける
act_st = hist[["race_id", "lane", "course", "st_time"]].drop_duplicates(["race_id", "lane"])
df = df.merge(act_st, on=["race_id", "lane"], how="left")
df = df.sort_values(["race_id", "lane"]).reset_index(drop=True)
df["course"] = df["course"].fillna(df["lane"]).astype(int)
ST_MED = float(df.loc[df["date"] < "2026-07-01", "st_time"].clip(0, .5).median())
SD_MED = float(df.loc[df["date"] < "2026-07-01", "st_std10"].median())
print(f"ST中央値{ST_MED:.3f} / STばらつき(10走)の中央値{SD_MED:.3f} / 対象{df['race_id'].nunique():,}R", flush=True)


def start_feats(course, st):
    """course, st: (n, 6) → スタート特徴量の辞書(各 (n,6))"""
    stc = np.clip(st, 0, None)
    order = np.argsort(course, axis=1)                       # コース順の艇
    st_by_course = np.take_along_axis(stc, order, axis=1)    # コース1〜6のST
    inner_min = np.minimum.accumulate(st_by_course, axis=1)  # 自分までの内側(自分含む)の最小ST
    inner_min_excl = np.concatenate([np.full((len(st), 1), np.nan), inner_min[:, :-1]], axis=1)
    inv = np.argsort(order, axis=1)                          # 艇→コース位置
    inner_excl = np.take_along_axis(inner_min_excl, inv, axis=1)
    rk = stc.argsort(axis=1).argsort(axis=1) + 1
    return {"course": course, "c_shift": course - (np.arange(6) + 1)[None, :], "st": stc, "st_rank": rk,
            "st_gap_min": stc - stc.min(axis=1, keepdims=True), "st_vs_inner": np.where(np.isnan(inner_excl), 0, stc - np.nan_to_num(inner_excl))}


SF = ["course", "c_shift", "st", "st_rank", "st_gap_min", "st_vs_inner"]
C_ST = FULL + SF


def attach(d, feats):
    d = d.copy()
    for k in SF:
        d[k] = feats[k].reshape(-1)
    return d


def draw_start(te6, n):
    """te6: レース×6艇の表 → (N_DRAW, n, 6) の course, st"""
    mu = te6["form_last10_avg_st"].fillna(te6["avg_st"]).fillna(ST_MED).values.reshape(n, 6)
    sd = te6["st_std10"].fillna(SD_MED).clip(.015, .12).values.reshape(n, 6)
    mae = te6["r_mae"].fillna(0).values.reshape(n, 6)
    lane = np.tile(np.arange(1, 7), (n, 1))
    st = rng.normal(mu[None], sd[None], size=(N_DRAW, n, 6))
    go = rng.random((N_DRAW, n, 6)) < mae[None]
    go[:, :, :3] = False                                     # 前付けは4〜6号艇だけ
    key = np.where(go, lane[None] - 10, lane[None])          # 前付け艇を先頭に、枠順は保つ
    course = key.argsort(axis=2).argsort(axis=2) + 1
    return course, st


def eval_tri(tri, act):
    a, b, c = act[0], act[1], act[2]
    m1 = np.array([tri[A_ == k].sum() for k in range(6)])
    pair = defaultdict(float); trio = defaultdict(float)
    for i in range(120):
        pair[frozenset((A_[i], B_[i]))] += tri[i]; trio[frozenset((A_[i], B_[i], C_[i]))] += tri[i]
    top5 = np.argsort(-tri)[:5]
    return dict(tan=int(m1.argmax() == a), q2=int(max(pair, key=pair.get) == frozenset((a, b))), q3=int(max(trio, key=trio.get) == frozenset((a, b, c))),
                t5=int(any((A_[i], B_[i], C_[i]) == (a, b, c) for i in top5)), ll1=-np.log(max(m1[a], 1e-9)),
                rho=spearmanr(-m1, np.argsort(act)).correlation)


recs = []
for start, end in LBLOCKS:
    te = df[(df["date"] >= start) & (df["date"] <= end) & df["race_id"].isin(LED)].reset_index(drop=True)
    tr = df[df["date"] < start]
    rids = te["race_id"].values[::6]; n = len(rids)
    if n == 0:
        continue
    print(f"[{start}〜{end}] 学習〜{tr['date'].max()} 対象{n:,}R 学習中...", flush=True)
    trf = attach(tr, start_feats(tr["course"].values.reshape(-1, 6), tr["st_time"].fillna(ST_MED).values.reshape(-1, 6)))
    m1 = fit(trf, C_ST, "is_winner")
    mu = te["form_last10_avg_st"].fillna(te["avg_st"]).fillna(ST_MED).values.reshape(n, 6)
    pe = m1.predict(attach(te, start_feats(np.tile(np.arange(1, 7), (n, 1)), mu))[C_ST]).reshape(n, 6); pe = pe / pe.sum(1, keepdims=True)
    course, st = draw_start(te, n)
    acc = np.zeros((n, 6)); acc2 = np.zeros((n, 6))
    for k in range(N_DRAW):
        p = m1.predict(attach(te, start_feats(course[k], st[k]))[C_ST]).reshape(n, 6)
        p = np.where(st[k] < 0, 0, p)                        # フライングはその回の1着なし
        p = p / p.sum(1, keepdims=True).clip(1e-12)
        acc += p; acc2 += p * p
    pm = acc / N_DRAW; psd = np.sqrt(np.maximum(acc2 / N_DRAW - pm ** 2, 0))
    for i, rid in enumerate(rids):
        x = LED[rid]; t2b = x["t2b"].astype(float); p1 = x["p1_2b"].astype(float); act = x["act"]
        out = dict(rid=rid, date=x["date"], month=rid[:6], hendo=psd[i][pm[i].argmax()], p1_3=pm[i].max(), p1_2b=p1.max(),
                   f_rate=float((st[:, i, :] < 0).mean()), mae_rate=float((course[:, i, :] != np.arange(1, 7)).any(1).mean()))
        for name, pf in (("案2b", p1), ("案3e(期待値)", pe[i]), ("案3(MC)", pm[i])):
            t = t2b * (pf / p1.clip(1e-9))[A_]; t = t / t.sum()
            for k, v in eval_tri(t, act).items():
                out[f"{k}:{name}"] = v
        recs.append(out)
    print("  完了", flush=True)

D = pd.DataFrame(recs)
D.to_pickle(r"Y:\マイドライブ\boat\data_raw\a3_eval_1105.pkl")
SYS = ["案2b", "案3e(期待値)", "案3(MC)"]
LAB = [("tan", "単勝"), ("q2", "2連複"), ("q3", "3連複1点"), ("t5", "3連単5点"), ("ll1", "1着log-loss"), ("rho", "順位相関")]


def ci(v):
    v = np.asarray(v, float); idx = rng.integers(0, len(v), size=(2000, len(v))); mm = v[idx].mean(1)
    return v.mean(), np.percentile(mm, 2.5), np.percentile(mm, 97.5)


def table(d, title):
    print(f"\n===== {title}({len(d):,}R) =====")
    t = pd.DataFrame({s: {lab: d[f"{k}:{s}"].mean() for k, lab in LAB} for s in SYS}).T
    print(t.to_string(float_format=lambda x: f"{x:.4f}"))
    for s in SYS[1:]:
        print(f"  差({s} − 案2b):")
        for k, lab in LAB:
            v = d[f"{k}:{s}"] - d[f"{k}:案2b"]
            if k == "ll1":
                v = -v
            mu, lo, hi = ci(v)
            unit = "pt" if k in ("tan", "q2", "q3", "t5") else ""
            f = 100 if unit else 1
            print(f"    {lab}: {mu * f:+.2f}{unit} [{lo * f:+.2f}, {hi * f:+.2f}]" + ("  ◎上がった" if lo > 0 else ("  ▲下がった" if hi < 0 else "")))


table(D, "全期間 7/1〜11/4(各月を前月末までで学習)")
table(D[D["date"] <= "2026-08-31"], "前半 7/1〜8/31")
table(D[D["date"] >= "2026-09-01"], "後半 9/1〜11/4")
print("\n===== 月別 単勝・3連単5点 =====")
print(D.groupby("month").apply(lambda g: pd.Series({f"{lab}:{s}": g[f"{k}:{s}"].mean() for k, lab in (("tan", "単勝"), ("t5", "3単5点")) for s in SYS})).to_string(float_format=lambda x: f"{x:.3f}"))

print("\n===== 変動幅(r1の1着確率が引きごとにどれだけ揺れるか)で切ると、当たりやすさは変わるか(案3) =====")
q = pd.qcut(D["hendo"], 4, labels=["Q1(安定)", "Q2", "Q3", "Q4(揺れる)"])
print(D.groupby(q, observed=True).apply(lambda g: pd.Series({"R": len(g), "変動幅": g["hendo"].mean(), "r1の1着確率": g["p1_3"].mean(), "単勝": g["tan:案3(MC)"].mean(), "3連複1点": g["q3:案3(MC)"].mean(),
                                                            "3単5点": g["t5:案3(MC)"].mean(), "F率": g["f_rate"].mean(), "進入変更率": g["mae_rate"].mean()})).to_string(float_format=lambda x: f"{x:.3f}"))
print("[同じ1着確率の帯の中で、変動幅が大きいレースは当たりにくいか]")
D["band"] = pd.cut(D["p1_3"], [0, .3, .4, .5, .6, 1.01], labels=["<30%", "30〜40", "40〜50", "50〜60", "60%〜"])
for b, g in D.groupby("band", observed=True):
    if len(g) < 200:
        continue
    qq = pd.qcut(g["hendo"], 2, labels=["安定", "揺れる"])
    s = g.groupby(qq, observed=True)["tan:案3(MC)"].mean()
    print(f"  帯{b}: 安定{s.get('安定', np.nan):.1%} / 揺れる{s.get('揺れる', np.nan):.1%}({len(g)}R)")
up = any(ci(D[f"{k}:案3(MC)"] - D[f"{k}:案2b"])[1] > 0 for k, _ in LAB[:4]); down = any(ci(D[f"{k}:案3(MC)"] - D[f"{k}:案2b"])[2] < 0 for k, _ in LAB[:4])
ll_ok = ci(D["ll1:案2b"] - D["ll1:案3(MC)"])[1] > 0
print(f"\n判定: A(1着log-lossが有意に改善) {'合格' if ll_ok else '不合格'} / B(的中率が1つ以上有意に上がり、どれも下がらない) {'合格' if up and not down else '不合格'}")
