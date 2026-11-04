# -*- coding: utf-8 -*-
"""案2bが市場より高く見た組を狙う(期待値買い)は確定オッズで儲かるか(2026-11-05ケンさん「確定オッズが20倍なのは狙いどころでは」)

    py -X utf8 test/sim_2b_value_bets_1105.py

材料: 案2bの台帳(7/1〜11/4)+締切前3連単オッズ(108通り以上あるレース)+確定払戻
買い方(結果を見る前に固定・100円/点):
  3連単: 期待値 = 案2bの確率 × 締切前オッズ が閾値(1.0 / 1.2 / 1.5 / 2.0)以上の組を買う。1レース上限(3点 / 10点 / 無制限)
         さらに「1着が1号艇の組だけ」(案2bの独自情報は1号艇の過小評価の修正に集中しているため)と、締切前オッズの帯(〜10倍/10〜30/30〜100/100倍〜)で分ける
  3連複: 同じく 案2bの3連複確率 × 締切前3連複相当オッズ(3連単オッズの逆数の合計から換算) で閾値以上を買う
期間: 発見用 7/1〜8/31 / 確認用 9/1〜11/4。合格 = 確認用で回収率>100%・的中30本以上・最大1本除いても100%超・発見用でも100%超
払戻は確定オッズ(締切前より的中組は平均で下がる)。締切前オッズは記録時刻がまちまちで、実際の購入時に同じ値が見えるとは限らない
"""
import pickle
import sqlite3
from collections import defaultdict
from itertools import permutations

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
PERM3 = np.array(list(permutations(range(6), 3)))
IDX3 = {tuple(p): i for i, p in enumerate(PERM3)}
TRIO_KEY = np.array(["=".join(str(a + 1) for a in sorted(p)) for p in PERM3])
TRI_KEY = np.array(["-".join(str(a + 1) for a in p) for p in PERM3])
LED = pickle.load(open(r"Y:\マイドライブ\boat\data_raw\ledger_2b_1105.pkl", "rb"))
conn = sqlite3.connect(r"file:Y:\マイドライブ\boat\boat.db?mode=ro", uri=True, timeout=120)
odds = defaultdict(dict)
for rid, cb, o in conn.execute("SELECT race_id, combination, odds FROM odds WHERE bet_type='3連単' AND odds>0 AND fetched_at!='final-backfill' AND race_id>='20260701'"):
    odds[rid][cb] = o
pay = defaultdict(dict)
for rid, bt, cb, a in conn.execute("SELECT race_id, bet_type, combination, amount_yen FROM payouts WHERE race_id>='20260701' AND bet_type IN ('3連単','3連複')"):
    pay[rid][(bt, cb)] = a or 0
conn.close()

THR = [1.0, 1.2, 1.5, 2.0]; CAP = [3, 10, 120]
OB = [(0, 10, "〜10倍"), (10, 30, "10〜30倍"), (30, 100, "30〜100倍"), (100, 1e9, "100倍〜")]
bets = []   # 1行=1点
for x in LED:
    rid = x["rid"]
    if rid not in odds or len(odds[rid]) < 108 or rid not in pay:
        continue
    t = x["t2b"].astype(float)
    o = np.array([odds[rid].get(k, np.nan) for k in TRI_KEY]); q = np.where(np.isnan(o), 0, 1 / np.where(np.isnan(o), 1, o)); q = q / q.sum()
    ev = t * o
    # 3連複の換算オッズ: 同じ3艇の6通りの市場確率の合計 → 0.75/確率
    trio_q = pd.Series(q).groupby(TRIO_KEY).sum(); trio_t = pd.Series(t).groupby(TRIO_KEY).sum()
    trio_o = 0.75 / trio_q.clip(1e-6); trio_ev = trio_t * trio_o
    for i in np.argsort(-ev):
        if np.isnan(ev[i]) or ev[i] < 1.0:
            break
        bets.append(dict(rid=rid, date=x["date"], kind="3連単", key=TRI_KEY[i], ev=ev[i], odds_pre=o[i], p=t[i], q=q[i], head1=int(PERM3[i][0] == 0),
                         rank=int(np.sum(ev > ev[i])), ret=pay[rid].get(("3連単", TRI_KEY[i]), 0)))
    for n, (k, v) in enumerate(trio_ev.sort_values(ascending=False).items()):
        if v < 1.0:
            break
        bets.append(dict(rid=rid, date=x["date"], kind="3連複", key=k, ev=v, odds_pre=trio_o[k], p=trio_t[k], q=trio_q[k], head1=int("1" in k.split("=")),
                         rank=n, ret=pay[rid].get(("3連複", k), 0)))
Bt = pd.DataFrame(bets)
nR = len({x["rid"] for x in LED if x["rid"] in odds and len(odds[x["rid"]]) >= 108 and x["rid"] in pay})
print(f"対象 {nR:,}R(締切前オッズあり)。期待値1.0以上の候補 3連単{(Bt['kind'] == '3連単').sum():,}点 / 3連複{(Bt['kind'] == '3連複').sum():,}点")
Bt["period"] = np.where(Bt["date"] <= "2026-08-31", "発見", "確認")
Bt["ob"] = pd.cut(Bt["odds_pre"], [0, 10, 30, 100, 1e9], labels=[l for _, _, l in OB])


def sc(d):
    if len(d) == 0:
        return "—"
    inv = len(d) * 100; r = d["ret"].sum()
    return f"{len(d):,}点/{d['rid'].nunique():,}R 的中{(d['ret'] > 0).sum()} 回収率{r / inv:.1%}(最大1本除く{(r - d['ret'].max()) / inv:.1%})"


for kind in ("3連単", "3連複"):
    print(f"\n===== {kind}: 期待値の閾値 × 1レース上限 =====")
    for thr in THR:
        for cap in CAP:
            d = Bt[(Bt["kind"] == kind) & (Bt["ev"] >= thr) & (Bt["rank"] < cap)]
            print(f"  期待値{thr:.1f}以上・上限{cap if cap < 120 else '無'}点: 発見 {sc(d[d['period'] == '発見'])} / 確認 {sc(d[d['period'] == '確認'])}")
    print(f"  --- 1着(3連複は3艇中)に1号艇を含む組だけ ---")
    for thr in (1.2, 1.5):
        for cap in (3, 10):
            d = Bt[(Bt["kind"] == kind) & (Bt["ev"] >= thr) & (Bt["rank"] < cap) & (Bt["head1"] == 1)]
            print(f"  期待値{thr:.1f}以上・上限{cap}点・1号艇: 発見 {sc(d[d['period'] == '発見'])} / 確認 {sc(d[d['period'] == '確認'])}")
    print(f"  --- 締切前オッズの帯別(期待値1.2以上・上限10点) ---")
    for _, _, lab in OB:
        d = Bt[(Bt["kind"] == kind) & (Bt["ev"] >= 1.2) & (Bt["rank"] < 10) & (Bt["ob"] == lab)]
        print(f"  {lab}: 発見 {sc(d[d['period'] == '発見'])} / 確認 {sc(d[d['period'] == '確認'])}")

print("\n===== 期待値1.2以上・上限10点(3連単)の的中組: 締切前オッズと確定オッズ =====")
d = Bt[(Bt["kind"] == "3連単") & (Bt["ev"] >= 1.2) & (Bt["rank"] < 10) & (Bt["ret"] > 0)].copy()
d["odds_fin"] = d["ret"] / 100; d["drop"] = d["odds_fin"] / d["odds_pre"] - 1
print(f"  的中{len(d)}本: 締切前オッズ中央値{d['odds_pre'].median():.1f}倍 → 確定{d['odds_fin'].median():.1f}倍(中央値の下落{d['drop'].median():+.0%})。締切前のままなら回収率は{(d['odds_pre'] * 100).sum() / (len(Bt[(Bt['kind'] == '3連単') & (Bt['ev'] >= 1.2) & (Bt['rank'] < 10)]) * 100):.0%}だった")
print("\n===== 月別(3連単・期待値1.2以上・上限10点) =====")
d = Bt[(Bt["kind"] == "3連単") & (Bt["ev"] >= 1.2) & (Bt["rank"] < 10)]
print("  " + " / ".join(f"{m[4:]}月 {g['ret'].sum() / (len(g) * 100):.0%}({len(g)}点)" for m, g in d.groupby(d["date"].str[:7])))
