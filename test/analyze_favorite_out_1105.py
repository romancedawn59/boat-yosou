# -*- coding: utf-8 -*-
"""市場の1番人気が4着以下に終わったレースの率と、それをシステムで予想できるか(2026-11-05ケンさん指示)

    py -X utf8 test/analyze_favorite_out_1105.py

材料: 案2bの台帳(7/1〜11/4)+締切前3連単オッズ(108通り以上あるレース)。1番人気 = 締切前オッズから出した1着確率が最大の艇
① 1番人気が4着以下(3着以内を外す)の率。参考に案2bのr1・1号艇も。月・場・グレード・1番人気の枠・市場の1着確率帯ごと
② 予想できるか: 案2bが1番人気につけた3着内確率・市場自身の3着内確率・M0 で「4着以下」をどれだけ見分けられるか(帯ごとの較正とAUC)
③ 4着以下になったレースの配当と、「1番人気が飛ぶ」と読んだレースで1番人気を外した買い方(案2bの確率順)の回収率
記述的な調査で事前宣言ではない
"""
import pickle
import sqlite3
from collections import defaultdict
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 250)
V = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
     13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山", 19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}
PERM3 = np.array(list(permutations(range(6), 3)))
IDX3 = {tuple(p): i for i, p in enumerate(PERM3)}
TOP3 = [(PERM3 == k).any(1) for k in range(6)]
LED = pickle.load(open(r"Y:\マイドライブ\boat\data_raw\ledger_2b_1105.pkl", "rb"))
conn = sqlite3.connect(r"file:Y:\マイドライブ\boat\boat.db?mode=ro", uri=True, timeout=120)
odds = defaultdict(dict)
for rid, cb, o in conn.execute("SELECT race_id, combination, odds FROM odds WHERE bet_type='3連単' AND odds>0 AND fetched_at!='final-backfill' AND race_id>='20260701'"):
    odds[rid][cb] = o
pay = defaultdict(dict)
for rid, bt, cb, a in conn.execute("SELECT race_id, bet_type, combination, amount_yen FROM payouts WHERE race_id>='20260701' AND bet_type IN ('3連単','3連複','複勝')"):
    pay[rid][(bt, cb)] = a or 0
meta = pd.read_sql_query("SELECT race_id, venue_code, grade FROM races WHERE date>='2026-07-01'", conn).set_index("race_id")
conn.close()


def market_vec(d):
    q = np.zeros(120)
    for cb, o in d.items():
        a, b, c = (int(x) - 1 for x in cb.split("-")); q[IDX3[(a, b, c)]] = 1 / o
    return q / q.sum()


rows = []
for x in LED:
    rid = x["rid"]; t = x["t2b"].astype(float); act = x["act"]; p1 = x["p1_2b"].astype(float); pm0 = x["p1_m0"].astype(float)
    r1 = int(np.argmax(p1))
    rec = dict(rid=rid, date=x["date"], month=rid[:6], r1=r1, r1_out=int(r1 not in act[:3]), l1_out=int(0 not in act[:3]), act=act,
               tri_pay=pay[rid].get(("3連単", "-".join(str(a + 1) for a in act[:3]))), trio_pay=pay[rid].get(("3連複", "=".join(str(a + 1) for a in sorted(act[:3])))))
    if rid in odds and len(odds[rid]) >= 108:
        q = market_vec(odds[rid]); q1 = np.array([q[PERM3[:, 0] == k].sum() for k in range(6)]); fav = int(np.argmax(q1))
        tm0 = x["tm0"].astype(float)
        rec.update(fav=fav, fav_lane=fav + 1, q_fav1=q1[fav], q_fav3=q[TOP3[fav]].sum(), p2b_fav1=p1[fav], p2b_fav3=t[TOP3[fav]].sum(), pm0_fav3=tm0[TOP3[fav]].sum(),
                   fav_out=int(fav not in act[:3]), fav_win=int(act[0] == fav), fav_is_r1=int(fav == r1), q=q, t=t)
    rows.append(rec)
L = pd.DataFrame(rows).join(meta, on="rid")
F = L.dropna(subset=["fav"]).copy()
print(f"===== ① 1番人気が4着以下に終わった率 =====")
print(f"締切前オッズがある {len(F):,}R(7/1〜11/4): 1番人気が4着以下 {F['fav_out'].mean():.1%}({int(F['fav_out'].sum()):,}R) / 1番人気の1着 {F['fav_win'].mean():.1%}")
print(f"参考 全{len(L):,}R: 案2bのr1が4着以下 {L['r1_out'].mean():.1%} / 1号艇が4着以下 {L['l1_out'].mean():.1%}")
print(f"1番人気と案2bのr1が同じ {F['fav_is_r1'].mean():.1%}。同じとき4着以下 {F.loc[F['fav_is_r1'] == 1, 'fav_out'].mean():.1%} / 違うとき 1番人気が4着以下 {F.loc[F['fav_is_r1'] == 0, 'fav_out'].mean():.1%}・r1が4着以下 {F.loc[F['fav_is_r1'] == 0, 'r1_out'].mean():.1%}")
print("[月別] " + " / ".join(f"{m[4:]}月 {g['fav_out'].mean():.1%}({len(g)}R)" for m, g in F.groupby("month")))
print("[1番人気の枠別] " + " / ".join(f"{int(k)}号艇 {g['fav_out'].mean():.1%}({len(g)}R)" for k, g in F.groupby("fav_lane")))
vt = F.groupby("venue_code")["fav_out"].agg(["size", "mean"]).sort_values("mean", ascending=False)
print("[場別(高い順)] " + " / ".join(f"{V[i]}{r['mean']:.0%}({int(r['size'])})" for i, r in vt.iterrows()))
print("[グレード別] " + " / ".join(f"{k} {g['fav_out'].mean():.1%}({len(g)}R)" for k, g in F.groupby(F["grade"].fillna("一般"))))
F["qband"] = pd.cut(F["q_fav1"], [0, .3, .4, .5, .6, .7, 1.01], labels=["<30%", "30〜40", "40〜50", "50〜60", "60〜70", "70%〜"], right=False)
print("[市場の1番人気の1着確率の帯別(4着以下率)] " + " / ".join(f"{k} {g['fav_out'].mean():.1%}({len(g)}R)" for k, g in F.groupby("qband", observed=True)))

print("\n===== ② システムは『1番人気が4着以下』を予想できるか =====")
F["pband"] = pd.cut(F["p2b_fav3"], [0, .6, .7, .8, .85, .9, 1.01], labels=["<60%", "60〜70", "70〜80", "80〜85", "85〜90", "90%〜"], right=False)
t = F.groupby("pband", observed=True).agg(R=("fav_out", "size"), 案2bの予想4着以下率=("p2b_fav3", lambda s: 1 - s.mean()), 市場の予想4着以下率=("q_fav3", lambda s: 1 - s.mean()), 実際=("fav_out", "mean"))
print("[案2bが1番人気につけた3着内確率の帯ごと]"); print(t.to_string(float_format=lambda v: f"{v:.1%}", formatters={"R": "{:,.0f}".format}))
print("[見分ける力 AUC]")
for lab, col in (("案2b(3着内確率)", "p2b_fav3"), ("今の作り方M0(3着内確率)", "pm0_fav3"), ("市場自身(3着内確率)", "q_fav3"), ("案2b(1着確率)", "p2b_fav1")):
    print(f"  {lab}: {roc_auc_score(F['fav_out'], -F[col]):.3f}")
# 案2bと市場の合成
z = 0.5 * F["p2b_fav3"] + 0.5 * F["q_fav3"]
print(f"  案2bと市場の平均: {roc_auc_score(F['fav_out'], -z):.3f}")
print("[市場と案2bの見方が分かれたとき(3着内確率の差)]")
F["d3"] = F["p2b_fav3"] - F["q_fav3"]
for lab, s in (("案2bの方が弱気(−5pt以下)", F[F["d3"] <= -.05]), ("ほぼ同じ(±5pt)", F[F["d3"].abs() < .05]), ("案2bの方が強気(+5pt以上)", F[F["d3"] >= .05])):
    print(f"  {lab}: {len(s):,}R 案2b{s['p2b_fav3'].mean():.1%} 市場{s['q_fav3'].mean():.1%} → 実際の3着内 {1 - s['fav_out'].mean():.1%}")

print("\n===== ③ 4着以下になったレースの配当と、『飛ぶ』と読んだレースで1番人気を外す買い方 =====")
out = F[F["fav_out"] == 1]; inn = F[F["fav_out"] == 0]
print(f"1番人気が4着以下: 3連単払戻 中央値{out['tri_pay'].median():,.0f}円・万舟{(out['tri_pay'] >= 10000).mean():.1%} / 3連複 中央値{out['trio_pay'].median():,.0f}円")
print(f"1番人気が3着以内: 3連単払戻 中央値{inn['tri_pay'].median():,.0f}円・万舟{(inn['tri_pay'] >= 10000).mean():.1%} / 3連複 中央値{inn['trio_pay'].median():,.0f}円")


def anti_fav(row, k_trio=1, k_tri=5):
    """1番人気を除いた5艇で、案2bの確率が高い順に 3連複k_trio点・3連単k_tri点を買う"""
    fav = int(row["fav"]); t = row["t"]; rid = row["rid"]
    mask = ~(PERM3 == fav).any(1)
    trio = defaultdict(float)
    for i in np.where(mask)[0]:
        trio["=".join(str(a + 1) for a in sorted(PERM3[i]))] += t[i]
    trio_pick = sorted(trio, key=trio.get, reverse=True)[:k_trio]
    tri_pick = ["-".join(str(a + 1) for a in PERM3[i]) for i in sorted(np.where(mask)[0], key=lambda i: -t[i])[:k_tri]]
    return sum(pay[rid].get(("3連複", c), 0) for c in trio_pick), sum(pay[rid].get(("3連単", c), 0) for c in tri_pick)


res = F.apply(anti_fav, axis=1, result_type="expand"); F["anti_trio"] = res[0]; F["anti_tri5"] = res[1]
F["fuku_r1"] = [pay[r].get(("複勝", str(k + 1)), 0) for r, k in zip(F["rid"], F["r1"])]
print("[『1番人気が飛ぶ』と読んだレース(案2bの3着内確率が低い順の区分)で、1番人気を外した買い方]")
F["pq"] = pd.qcut(F["p2b_fav3"], 5, labels=["Q1(飛びそう)", "Q2", "Q3", "Q4", "Q5(残りそう)"])
t = F.groupby("pq", observed=True).apply(lambda g: pd.Series({"R": len(g), "実際に4着以下": g["fav_out"].mean(), "3連複1点(人気外し)": g["anti_trio"].sum() / (len(g) * 100), "3連単5点(人気外し)": g["anti_tri5"].sum() / (len(g) * 500),
                                                              "的中率3複": (g["anti_trio"] > 0).mean(), "的中率3単5": (g["anti_tri5"] > 0).mean()}))
print(t.to_string(float_format=lambda v: f"{v:.1%}", formatters={"R": "{:,.0f}".format}))
s = F[F["d3"] <= -.05]
print(f"[案2bが市場より5pt以上弱気の{len(s):,}Rだけ] 実際に4着以下{s['fav_out'].mean():.1%} / 3連複1点(人気外し) {s['anti_trio'].sum() / (len(s) * 100):.1%} / 3連単5点(人気外し) {s['anti_tri5'].sum() / (len(s) * 500):.1%}")
out = F[F["fav_out"] == 1]
print("[参考: 1番人気が4着以下だったレースだけ(後知恵)で人気外しを買っていたら] " + f"3連複1点 {out['anti_trio'].sum() / (len(out) * 100):.0%} / 3連単5点 {out['anti_tri5'].sum() / (len(out) * 500):.0%}")
