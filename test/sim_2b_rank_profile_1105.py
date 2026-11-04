# -*- coding: utf-8 -*-
"""案2bの r1〜r6 それぞれの「予想1着率」「予想3連対率」を別途出し、レースごとに買い方を変えると良くなるか(2026-11-05ケンさん提案)

    py -X utf8 test/sim_2b_rank_profile_1105.py

■ 材料: data_raw/ledger_2b_1105.pkl(案2bの3連単120通りの確率・7/1〜11/4・各月を前月末までで学習)+ DBの払戻
   r1〜r6 = 案2bの1着確率順。w_k = r_kの予想1着率、s_k = r_kの予想3連対率(120通りのうちr_kが3着以内に入る確率の合計)
   僅差の物差し = w1−w2(1着の僅差)、s3−s4(3番手と4番手の差)、上位3艇の3連対率の合計 s1+s2+s3(3艇で決まりそうか)
■ 期間(結果を見る前に固定): 発見用 7/1〜8/31 / 確認用 9/1〜11/4。配当100円/点、6艇完走レースのみ
■ 買い方のメニュー(10種・点数固定)
   S1 3複r1r2r3(1点) / S2 3複r1軸r2r3r4(3点) / S3 3複4艇ボックス(4点) / S4 3単r1r2r3ボックス(6点)
   S5 3単r1→r2r3→r2r3r4フォーメーション(4点) / S6 3単r1→r2r3r4→r2r3r4(6点) / S7 3単r1r2の2頭軸→3着r3r4(4点)
   S8 3複r1軸r2〜r5流し(6点) / S9 案2bの3連単上位5点 / S10 2連複r1=r2(1点)
■ 調べること
  (1) 較正: 予想3連対率 s_k を4分位に切り、r_kが実際に3着以内に入った率を見る(予想が高いほど実際も高ければ情報がある)。1着率も同様
  (2) ケンさんの手ルール
      ルールA: s4が高い(発見用の上位25%)なら S3(3複4艇ボックス)、低ければ S4(3単r1r2r3ボックス)
      ルールB: w3が低い(発見用の下位25%)なら S5(r1からのフォーメーション)、そうでなければ S4
      ルールC: s1+s2+s3が高い(上位25%)なら S4、低ければ S3
      ルールA+B: s4高→S3 / s4低かつw3低→S5 / それ以外→S4
      それぞれを、固定のS3・S4・S5と比べる
  (3) 対応表: レースの型 = s4の4分位 × w3の4分位(16型)。発見用で型ごとに回収率が最も良いメニューを選び、確認用で採点
      比べる相手 = 確認用で最も良い固定メニュー。もう1つ、的中率(100円あたりの的中)で選ぶ対応表も作る
■ 合格
   実用合格 = 確認用で回収率>100%・的中30本以上・最大1本除いても100%超
   相対合格 = 確認用で、適応型(ルールまたは対応表)が同じレースの最良の固定メニューを回収率で上回り、レースごとの差の95%区間が0より上
   事前宣言ではない探索。結果を見てから型や閾値を動かした場合は後出しと明記する
"""
import pickle
import sqlite3
from collections import defaultdict
from itertools import permutations

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
rng = np.random.default_rng(1105)
PERM3 = np.array(list(permutations(range(6), 3)))
LED = pickle.load(open(r"Y:\マイドライブ\boat\data_raw\ledger_2b_1105.pkl", "rb"))
conn = sqlite3.connect(r"file:Y:\マイドライブ\boat\boat.db?mode=ro", uri=True, timeout=120)
PAY = defaultdict(dict)
for rid, bt, cb, a in conn.execute("SELECT race_id, bet_type, combination, amount_yen FROM payouts WHERE race_id>='20260701' AND bet_type IN ('3連単','3連複','2連複')"):
    PAY[rid][(bt, cb)] = a or 0
conn.close()
DISC = ("2026-07-01", "2026-08-31"); CONF = ("2026-09-01", "2026-11-04")


def k3(a, b, c): return "=".join(map(str, sorted((a, b, c))))
def t3(a, b, c): return f"{a}-{b}-{c}"


def menu(r, tri):
    r1, r2, r3, r4, r5, r6 = r
    top5 = [tuple(PERM3[i] + 1) for i in np.argsort(-tri)[:5]]
    return {
        "S1 3複r1r2r3": [("3連複", k3(r1, r2, r3))],
        "S2 3複r1軸3点": [("3連複", k3(r1, r2, r3)), ("3連複", k3(r1, r2, r4)), ("3連複", k3(r1, r3, r4))],
        "S3 3複4艇ボックス": [("3連複", k3(*c)) for c in ((r1, r2, r3), (r1, r2, r4), (r1, r3, r4), (r2, r3, r4))],
        "S4 3単r1r2r3ボックス": [("3連単", t3(*p)) for p in permutations((r1, r2, r3), 3)],
        "S5 3単r1→r2r3→r2r3r4": [("3連単", t3(r1, b, c)) for b in (r2, r3) for c in (r2, r3, r4) if c != b],
        "S6 3単r1→r2r3r4→r2r3r4": [("3連単", t3(r1, b, c)) for b, c in permutations((r2, r3, r4), 2)],
        "S7 3単r1r2の2頭軸→r3r4": [("3連単", t3(a, b, c)) for a, b in ((r1, r2), (r2, r1)) for c in (r3, r4)],
        "S8 3複r1軸r2〜r5流し": [("3連複", k3(r1, b, c)) for b, c in [(r2, r3), (r2, r4), (r2, r5), (r3, r4), (r3, r5), (r4, r5)]],
        "S9 3単上位5点": [("3連単", t3(*p)) for p in top5],
        "S10 2複r1=r2": [("2連複", "=".join(map(str, sorted((r1, r2)))))],
    }


recs = []
for x in LED:
    rid = x["rid"]
    if rid not in PAY:
        continue
    tri = x["t2b"].astype(float); p1 = x["p1_2b"].astype(float)
    order = np.argsort(-p1); r = [int(i) + 1 for i in order]
    s = np.array([tri[(PERM3 == k).any(1)].sum() for k in order])     # r1〜r6の予想3連対率
    w = p1[order]                                                      # r1〜r6の予想1着率
    act = x["act"]                                                     # 1〜6着の艇(0始まり)
    rec = dict(rid=rid, date=x["date"], month=rid[:6], w1=w[0], w2=w[1], w3=w[2], w4=w[3], s1=s[0], s2=s[1], s3=s[2], s4=s[3], s5=s[4],
               gap_w=w[0] - w[1], gap_s=s[2] - s[3], s123=s[0] + s[1] + s[2])
    for k in range(6):
        rec[f"hit1_r{k + 1}"] = int(act[0] == order[k]); rec[f"hit3_r{k + 1}"] = int(order[k] in act[:3])
    for name, lst in menu(r, tri).items():
        rec[f"ret:{name}"] = sum(PAY[rid].get(t, 0) for t in lst); rec[f"n:{name}"] = len(lst)
    recs.append(rec)
D = pd.DataFrame(recs)
A = D[(D["date"] >= DISC[0]) & (D["date"] <= DISC[1])].copy(); B = D[(D["date"] >= CONF[0]) & (D["date"] <= CONF[1])].copy()
MENU = [c[4:] for c in D.columns if c.startswith("ret:")]
print(f"対象 {len(D):,}R / 発見用 {len(A):,}R / 確認用 {len(B):,}R")


def qcut_by_A(col):
    q = np.quantile(A[col], [.25, .5, .75]); edges = [-np.inf, *q, np.inf]; lab = ["Q1(低)", "Q2", "Q3", "Q4(高)"]
    return pd.cut(A[col], edges, labels=lab), pd.cut(B[col], edges, labels=lab), q


print("\n===== (1) 較正: 予想3連対率・予想1着率は当たっているか(確認用) =====")
for k in (1, 2, 3, 4, 5):
    ga, gb, q = qcut_by_A(f"s{k}")
    t = B.groupby(gb, observed=True).apply(lambda g: pd.Series({"R": len(g), "予想3連対率": g[f"s{k}"].mean(), "実際3連対率": g[f"hit3_r{k}"].mean()}))
    print(f"  r{k}の3連対率: " + " / ".join(f"{i} 予想{row['予想3連対率']:.1%}→実際{row['実際3連対率']:.1%}" for i, row in t.iterrows()))
for k in (1, 2, 3, 4):
    ga, gb, q = qcut_by_A(f"w{k}")
    t = B.groupby(gb, observed=True).apply(lambda g: pd.Series({"予想1着率": g[f"w{k}"].mean(), "実際1着率": g[f"hit1_r{k}"].mean()}))
    print(f"  r{k}の1着率:   " + " / ".join(f"{i} 予想{row['予想1着率']:.1%}→実際{row['実際1着率']:.1%}" for i, row in t.iterrows()))


def score(d, name, mask=None):
    if mask is not None:
        d = d[mask]
    v = d[f"ret:{name}"].values; inv = d[f"n:{name}"].sum() * 100
    return dict(R=len(d), 点数=inv / 100, 的中=int((v > 0).sum()), 的中率=(v > 0).mean() if len(d) else np.nan, 回収率=v.sum() / inv if inv else np.nan,
                最大1本除く=(v.sum() - v.max()) / inv if inv else np.nan)


FMT = {"的中率": "{:.1%}".format, "回収率": "{:.1%}".format, "最大1本除く": "{:.1%}".format, "発見回収率": "{:.1%}".format, "確認回収率": "{:.1%}".format,
       "発見的中率": "{:.1%}".format, "確認的中率": "{:.1%}".format, "確認最大1本除く": "{:.1%}".format, "点数": "{:.1f}".format}

print("\n===== 固定メニュー10種(全レース) =====")
rows = [dict(メニュー=n, 点数=score(A, n)["点数"] / len(A), 発見的中率=score(A, n)["的中率"], 発見回収率=score(A, n)["回収率"],
             確認的中率=score(B, n)["的中率"], 確認回収率=score(B, n)["回収率"], 確認最大1本除く=score(B, n)["最大1本除く"]) for n in MENU]
print(pd.DataFrame(rows).to_string(index=False, formatters=FMT))


def adaptive(d, choice):
    """choice: レースごとのメニュー名の配列 → 払戻と投資の配列"""
    ret = np.array([d[f"ret:{c}"].values[i] for i, c in enumerate(choice)]); n = np.array([d[f"n:{c}"].values[i] for i, c in enumerate(choice)])
    return ret, n


def compare(label, d, choice, fixed_names):
    ret, n = adaptive(d, choice); inv = n.sum() * 100
    print(f"  {label}: 1Rあたり{n.mean():.1f}点 的中{(ret > 0).mean():.1%} 回収率{ret.sum() / inv:.1%}(最大1本除く{(ret.sum() - ret.max()) / inv:.1%})"
          + "  内訳 " + " / ".join(f"{k}:{v}R" for k, v in pd.Series(choice).value_counts().items()))
    best = None
    for fn in fixed_names:
        sf = score(d, fn)
        if best is None or sf["回収率"] > best[1]["回収率"]:
            best = (fn, sf)
    fn, sf = best
    # レースごとの差(100円あたりの払戻の差)で95%区間
    da = ret / n * 1 - d[f"ret:{fn}"].values / d[f"n:{fn}"].values
    idx = rng.integers(0, len(da), size=(2000, len(da))); mm = da[idx].mean(1)
    lo, hi = np.percentile(mm, [2.5, 97.5])
    print(f"     最良の固定 {fn}: 的中{sf['的中率']:.1%} 回収率{sf['回収率']:.1%} → 差(100円あたり) {da.mean():+.2f}円 [{lo:+.2f}, {hi:+.2f}]"
          + ("  ◎相対合格" if lo > 0 else ""))
    return ret.sum() / inv


print("\n===== (2) ケンさんの手ルール(閾値は発見用の分位で固定し、確認用で採点) =====")
q_s4 = np.quantile(A["s4"], .75); q_w3 = np.quantile(A["w3"], .25); q_s123 = np.quantile(A["s123"], .75)
print(f"  閾値: s4高={q_s4:.1%}以上 / w3低={q_w3:.1%}以下 / s1+s2+s3高={q_s123:.1%}以上")
for lab, d in (("発見用", A), ("確認用", B)):
    print(f" [{lab}]")
    compare("ルールA(s4高→S3 3複4艇ボックス / 低→S4 3単123ボックス)", d, np.where(d["s4"] >= q_s4, "S3 3複4艇ボックス", "S4 3単r1r2r3ボックス"), ["S3 3複4艇ボックス", "S4 3単r1r2r3ボックス"])
    compare("ルールB(w3低→S5 r1フォーメーション / 他→S4)", d, np.where(d["w3"] <= q_w3, "S5 3単r1→r2r3→r2r3r4", "S4 3単r1r2r3ボックス"), ["S5 3単r1→r2r3→r2r3r4", "S4 3単r1r2r3ボックス"])
    compare("ルールC(s123高→S4 / 低→S3)", d, np.where(d["s123"] >= q_s123, "S4 3単r1r2r3ボックス", "S3 3複4艇ボックス"), ["S3 3複4艇ボックス", "S4 3単r1r2r3ボックス"])
    ch = np.where(d["s4"] >= q_s4, "S3 3複4艇ボックス", np.where(d["w3"] <= q_w3, "S5 3単r1→r2r3→r2r3r4", "S4 3単r1r2r3ボックス"))
    compare("ルールA+B", d, ch, ["S3 3複4艇ボックス", "S4 3単r1r2r3ボックス", "S5 3単r1→r2r3→r2r3r4"])

print("\n===== (3) 対応表: 型(s4の4分位×w3の4分位=16型)ごとに発見用で最良のメニューを選び、確認用で採点 =====")
ga4, gb4, _ = qcut_by_A("s4"); ga3, gb3, _ = qcut_by_A("w3")
A["type"] = ga4.astype(str) + "×" + ga3.astype(str); B["type"] = gb4.astype(str) + "×" + gb3.astype(str)
for crit in ("回収率", "的中率"):
    table = {}
    for ty, g in A.groupby("type"):
        best = max(MENU, key=lambda n: (score(g, n)["回収率"] if crit == "回収率" else score(g, n)["的中"] / score(g, n)["点数"]))
        table[ty] = best
    print(f" [{crit}で選ぶ対応表] " + " / ".join(f"{k}→{v.split()[0]}" for k, v in sorted(table.items())))
    for lab, d in (("発見用(選んだ期間・甘い)", A), ("確認用", B)):
        ch = d["type"].map(table).values
        print(f"  {lab}:", end="")
        compare("対応表", d, ch, MENU)

print("\n===== 参考: 僅差の物差しで切った場合の固定メニューの回収率(確認用) =====")
for col, lab in (("gap_w", "w1−w2(1着の僅差)"), ("gap_s", "s3−s4(3番手と4番手の差)"), ("s123", "s1+s2+s3"), ("s4", "r4の予想3連対率"), ("w3", "r3の予想1着率")):
    ga, gb, q = qcut_by_A(col)
    print(f"  {lab}(区切り {', '.join(f'{v:.1%}' for v in q)})")
    for n in ("S1 3複r1r2r3", "S3 3複4艇ボックス", "S4 3単r1r2r3ボックス", "S5 3単r1→r2r3→r2r3r4", "S9 3単上位5点"):
        print(f"     {n}: " + " / ".join(f"{i} 的中{score(B, n, gb == i)['的中率']:.0%} 回収{score(B, n, gb == i)['回収率']:.0%}" for i in gb.cat.categories))
