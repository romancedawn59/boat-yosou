# -*- coding: utf-8 -*-
"""案2bの応用: r4まで絡めた買い目・レース選択・組み合わせの検証(2026-11-05ケンさん指示)

    py -X utf8 test/sim_2b_r4_tickets_1105.py

■ 材料: data_raw/ledger_2b_1105.pkl(案2bの3連単120通りの確率。各月を前月末までで学習)+ DBの払戻(全券種)
   r1〜r6 = 案2bの1着確率順。配当は100円/点、6艇とも完走したレースだけ(欠場返還なし)
■ 期間(結果を見る前に固定): 発見用 = 7/1〜8/31 / 確認用 = 9/1〜11/4。発見用で選んだものを確認用で採点する
■ ② r4を絡めた買い目(27種・点数固定)
   複勝r4 / 2連複r1=r4 / 2連単r1-r4 / 拡連複r1=r4 / 拡連複r4軸3点(r1,r2,r3)
   3連複: 124 / 134 / 234 / r4必含3点(124,134,234) / r1軸r4必含2点(124,134) / 4艇ボックス4点(123,124,134,234)
   3連単: r1-r2-r4 / r1-r4-r2 / r1-r3-r4 / r1-r4-r3 / r1軸r4必含4点 / r1軸r2r3r4順列6点 / 2着r4固定4点(r1-r4-r2,3,5,6)
          / 4艇ボックス24点
   案2bの確率で選ぶ: 3連複でr4入りの最上位1点 / 3連単でr4入りの最上位1点 / 3連単上位5点のうちr4入りだけ(可変・0点なら見送り)
          / 3連複上位3点にr4入りがあればそれ(可変) / 3連複上位2点(比較用) / 3連単上位5点(比較用) / 3連複r1r2r3(比較用)
■ ① レース選択の軸(券種ごとに全区分を採点)
   案2bの1位勝率の帯(<22.5/22.5〜30/30〜40/40〜50/50%〜) / r4の1着確率(4分位) / r4の3着内確率(4分位)
   / その買い目の案2b確率の合計(4分位。確率が高いレースだけ買う) / r1とr4の1着確率の比 r4÷r1(4分位)
■ ③ 組み合わせ(結果を見る前に固定した5つ)
   P1 複勝r4+3連複124+134(3点) / P2 3連複4艇ボックス+3連単r1軸r2r3r4順列(10点)
   / P3 2連複r1=r4+3連複124・134+3連単r1軸r4必含4点(7点) / P4 3連単上位5点+3連複r4必含3点(8点) / P5 拡連複r1=r4+複勝r4+2連複r1=r4(3点)
■ ④ 5種以上の採用
   発見用で単独の回収率が高い券種上位5(的中100本以上)を束ねたものと、発見用で良かった(券種×区分)上位5を束ねたものを確認用で採点
■ 合格(確認用): 回収率>100% かつ 的中30本以上 かつ 最大1本の払戻を除いても100%超 かつ 発見用でも100%超
   区分は多いので、偶然で数マスは100%超が出る前提で読む。事前宣言ではない探索
"""
import pickle
import sqlite3
from collections import defaultdict
from itertools import permutations

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
PERM3 = np.array(list(permutations(range(6), 3)))
LED = pickle.load(open(r"Y:\マイドライブ\boat\data_raw\ledger_2b_1105.pkl", "rb"))
conn = sqlite3.connect(r"file:Y:\マイドライブ\boat\boat.db?mode=ro", uri=True, timeout=120)
PAY = defaultdict(dict)
for rid, bt, cb, a in conn.execute("SELECT race_id, bet_type, combination, amount_yen FROM payouts WHERE race_id>='20260701'"):
    PAY[rid][(bt, cb)] = a or 0
conn.close()

DISC = ("2026-07-01", "2026-08-31"); CONF = ("2026-09-01", "2026-11-04")
BANDS = [0, .225, .30, .40, .50, 1.01]; BLAB = ["<22.5%", "22.5〜30", "30〜40", "40〜50", "50%〜"]


def k3(a, b, c): return "=".join(map(str, sorted((a, b, c))))
def k2(a, b): return "=".join(map(str, sorted((a, b))))
def t3(a, b, c): return f"{a}-{b}-{c}"


def tickets(r, tri):
    """r: r1〜r6の艇番(1始まり) / tri: 案2bの120通り確率 → {券種名: [(bet_type, combo), ...]}"""
    r1, r2, r3, r4, r5, r6 = r
    order = np.argsort(-tri)
    tri_keys = [(PERM3[i] + 1) for i in order]
    trio_p = defaultdict(float)
    for i, (a, b, c) in enumerate(PERM3 + 1):
        trio_p[k3(a, b, c)] += tri[i]
    trio_top = sorted(trio_p, key=trio_p.get, reverse=True)
    s4 = str(r4)
    T = {
        "複勝r4": [("複勝", s4)], "2連複r1=r4": [("2連複", k2(r1, r4))], "2連単r1-r4": [("2連単", f"{r1}-{r4}")],
        "拡連複r1=r4": [("拡連複", k2(r1, r4))], "拡連複r4軸3点": [("拡連複", k2(x, r4)) for x in (r1, r2, r3)],
        "3複124": [("3連複", k3(r1, r2, r4))], "3複134": [("3連複", k3(r1, r3, r4))], "3複234": [("3連複", k3(r2, r3, r4))],
        "3複r4必含3点": [("3連複", k3(r1, r2, r4)), ("3連複", k3(r1, r3, r4)), ("3連複", k3(r2, r3, r4))],
        "3複r1軸r4必含2点": [("3連複", k3(r1, r2, r4)), ("3連複", k3(r1, r3, r4))],
        "3複4艇ボックス4点": [("3連複", k3(*c)) for c in ((r1, r2, r3), (r1, r2, r4), (r1, r3, r4), (r2, r3, r4))],
        "3単r1-r2-r4": [("3連単", t3(r1, r2, r4))], "3単r1-r4-r2": [("3連単", t3(r1, r4, r2))],
        "3単r1-r3-r4": [("3連単", t3(r1, r3, r4))], "3単r1-r4-r3": [("3連単", t3(r1, r4, r3))],
        "3単r1軸r4必含4点": [("3連単", t3(r1, r2, r4)), ("3連単", t3(r1, r4, r2)), ("3連単", t3(r1, r3, r4)), ("3連単", t3(r1, r4, r3))],
        "3単r1軸r2r3r4順列6点": [("3連単", t3(r1, b, c)) for b, c in permutations((r2, r3, r4), 2)],
        "3単2着r4固定4点": [("3連単", t3(r1, r4, c)) for c in (r2, r3, r5, r6)],
        "3単4艇ボックス24点": [("3連単", t3(*p)) for p in permutations((r1, r2, r3, r4), 3)],
        "3複r4入り最上位1点": [("3連複", next(k for k in trio_top if s4 in k.split("=")))],
        "3単r4入り最上位1点": [("3連単", t3(*next(k for k in tri_keys if r4 in k)))],
        "3単上位5点のr4入りだけ": [("3連単", t3(*k)) for k in tri_keys[:5] if r4 in k],
        "3複上位3点のr4入りだけ": [("3連複", k) for k in trio_top[:3] if s4 in k.split("=")],
        "比較:3複上位2点": [("3連複", k) for k in trio_top[:2]], "比較:3単上位5点": [("3連単", t3(*k)) for k in tri_keys[:5]],
        "比較:3複r1r2r3": [("3連複", k3(r1, r2, r3))],
    }
    # 買い目の案2b確率の合計(レース選択の軸)
    prob = {}
    for name, lst in T.items():
        s = 0.0
        for bt, cb in lst:
            if bt == "3連単":
                a, b, c = map(int, cb.split("-")); s += tri[np.where((PERM3 == (a - 1, b - 1, c - 1)).all(1))[0][0]]
            elif bt == "3連複":
                s += trio_p[cb]
            elif bt == "2連単":
                a, b = map(int, cb.split("-")); s += tri[(PERM3[:, 0] == a - 1) & (PERM3[:, 1] == b - 1)].sum()
            elif bt == "2連複":
                a, b = map(int, cb.split("=")); s += tri[((PERM3[:, 0] == a - 1) & (PERM3[:, 1] == b - 1)) | ((PERM3[:, 0] == b - 1) & (PERM3[:, 1] == a - 1))].sum()
            elif bt == "拡連複":
                a, b = map(int, cb.split("=")); m = (PERM3 == a - 1).any(1) & (PERM3 == b - 1).any(1); s += tri[m].sum()
            else:  # 複勝
                a = int(cb); s += tri[(PERM3[:, :2] == a - 1).any(1)].sum()
        prob[name] = s
    return T, prob


recs = []
for x in LED:
    rid = x["rid"]
    if rid not in PAY:
        continue
    tri = x["t2b"].astype(float); p1 = x["p1_2b"].astype(float)
    r = [int(i) + 1 for i in np.argsort(-p1)]
    T, prob = tickets(r, tri)
    top3 = np.array([tri[(PERM3 == k).any(1)].sum() for k in range(6)])
    rec = dict(rid=rid, date=x["date"], month=rid[:6], p1=p1.max(), r4_p1=p1[r[3] - 1], r4_top3=top3[r[3] - 1], r4_over_r1=p1[r[3] - 1] / p1.max())
    for name, lst in T.items():
        rec[f"ret:{name}"] = sum(PAY[rid].get(k, 0) for k in lst); rec[f"n:{name}"] = len(lst); rec[f"prob:{name}"] = prob[name]
    recs.append(rec)
D = pd.DataFrame(recs)
D["band"] = pd.cut(D["p1"], BANDS, labels=BLAB, right=False)
A = D[(D["date"] >= DISC[0]) & (D["date"] <= DISC[1])].copy(); B = D[(D["date"] >= CONF[0]) & (D["date"] <= CONF[1])].copy()
NAMES = [c[4:] for c in D.columns if c.startswith("ret:")]
print(f"対象 {len(D):,}R / 発見用 {len(A):,}R({DISC[0]}〜{DISC[1]}) / 確認用 {len(B):,}R({CONF[0]}〜{CONF[1]})")


def score(d, name):
    v = d[f"ret:{name}"].values; inv = d[f"n:{name}"].sum() * 100
    if inv == 0:
        return dict(R=len(d), 点数=0, 的中=0, 投資=0, 回収率=np.nan, 最大1本除く=np.nan)
    return dict(R=len(d), 点数=int(d[f"n:{name}"].sum()), 的中=int((v > 0).sum()), 投資=int(inv), 回収率=v.sum() / inv, 最大1本除く=(v.sum() - v.max()) / inv)


FMT = {"回収率": "{:.1%}".format, "最大1本除く": "{:.1%}".format, "発見回収率": "{:.1%}".format, "確認回収率": "{:.1%}".format, "確認最大1本除く": "{:.1%}".format,
       "的中率": "{:.1%}".format, "発見的中率": "{:.1%}".format, "確認的中率": "{:.1%}".format}

print("\n===== ② r4を絡めた買い目 27種(全レース・100円/点) =====")
rows = []
for name in NAMES:
    sa, sb = score(A, name), score(B, name)
    rows.append(dict(買い目=name, 点数=sa["点数"] / max(sa["R"], 1), 発見的中率=sa["的中"] / sa["R"], 発見回収率=sa["回収率"], 確認的中率=sb["的中"] / sb["R"], 確認回収率=sb["回収率"], 確認最大1本除く=sb["最大1本除く"]))
T2 = pd.DataFrame(rows)
print(T2.to_string(index=False, formatters={**FMT, "点数": "{:.1f}".format}))

print("\n===== ① レース選択: 券種×区分(発見用で採点 → 上位10マスを確認用で採点) =====")
AX = {"帯": None, "r4の1着確率": "r4_p1", "r4の3着内確率": "r4_top3", "r4÷r1": "r4_over_r1"}
cells = []
for name in NAMES:
    for ax, col in AX.items():
        if ax == "帯":
            ga, gb = A["band"], B["band"]
        else:
            q = np.quantile(A[col], [.25, .5, .75]); edges = [-np.inf, *q, np.inf]
            ga = pd.cut(A[col], edges, labels=["Q1(低)", "Q2", "Q3", "Q4(高)"]); gb = pd.cut(B[col], edges, labels=["Q1(低)", "Q2", "Q3", "Q4(高)"])
        for lab in ga.cat.categories:
            sa = score(A[ga == lab], name)
            if sa["的中"] >= 50:
                cells.append(dict(買い目=name, 軸=ax, 区分=str(lab), 発見R=sa["R"], 発見的中=sa["的中"], 発見回収率=sa["回収率"], gb=(gb == lab)))
    # その買い目の案2b確率(4分位。券種ごとに分位を切る)
    col = f"prob:{name}"
    if A[col].nunique() > 10:
        q = np.quantile(A[col], [.25, .5, .75]); edges = [-np.inf, *q, np.inf]
        ga = pd.cut(A[col], edges, labels=["Q1(低)", "Q2", "Q3", "Q4(高)"]); gb = pd.cut(B[col], edges, labels=["Q1(低)", "Q2", "Q3", "Q4(高)"])
        for lab in ga.cat.categories:
            sa = score(A[ga == lab], name)
            if sa["的中"] >= 50:
                cells.append(dict(買い目=name, 軸="買い目の案2b確率", 区分=str(lab), 発見R=sa["R"], 発見的中=sa["的中"], 発見回収率=sa["回収率"], gb=(gb == lab)))
C = pd.DataFrame(cells).sort_values("発見回収率", ascending=False)
print(f"採点したマス {len(C):,}(的中50本以上) / 発見用で100%超 {(C['発見回収率'] > 1).sum()}マス")
rows = []
for _, c in C.head(10).iterrows():
    sb = score(B[c["gb"]], c["買い目"])
    ok = c["発見回収率"] > 1 and sb["回収率"] > 1 and sb["的中"] >= 30 and sb["最大1本除く"] > 1
    rows.append(dict(買い目=c["買い目"], 軸=c["軸"], 区分=c["区分"], 発見R=c["発見R"], 発見的中=c["発見的中"], 発見回収率=c["発見回収率"],
                     確認R=sb["R"], 確認的中=sb["的中"], 確認回収率=sb["回収率"], 確認最大1本除く=sb["最大1本除く"], 合格=("○" if ok else "×")))
SEL = pd.DataFrame(rows)
print(SEL.to_string(index=False, formatters=FMT))
print("\n[軸ごとの見え方(発見用): 区分の回収率の幅が大きい軸ほど『レース選択』に効く]")
for ax in list(AX) + ["買い目の案2b確率"]:
    g = C[C["軸"] == ax]
    if len(g):
        print(f"  {ax}: マス{len(g)} 回収率 中央値{g['発見回収率'].median():.1%} 最大{g['発見回収率'].max():.1%}({g.loc[g['発見回収率'].idxmax(), '買い目']}×{g.loc[g['発見回収率'].idxmax(), '区分']})")

print("\n===== ③ 組み合わせ P1〜P5(固定) =====")
PORT = {"P1 複勝r4+3複124+134": ["複勝r4", "3複124", "3複134"], "P2 3複4艇ボックス+3単r1軸順列6点": ["3複4艇ボックス4点", "3単r1軸r2r3r4順列6点"],
        "P3 2複r1=r4+3複124・134+3単r1軸r4必含4点": ["2連複r1=r4", "3複r1軸r4必含2点", "3単r1軸r4必含4点"],
        "P4 3単上位5点+3複r4必含3点": ["比較:3単上位5点", "3複r4必含3点"], "P5 拡連複r1=r4+複勝r4+2複r1=r4": ["拡連複r1=r4", "複勝r4", "2連複r1=r4"]}


def port_score(d, names, mask=None):
    if mask is not None:
        d = d[mask]
    ret = sum(d[f"ret:{n}"].values for n in names); inv = sum(d[f"n:{n}"].sum() for n in names) * 100
    return dict(R=len(d), 点数=inv // 100, 的中=int((ret > 0).sum()), 回収率=ret.sum() / inv if inv else np.nan, 最大1本除く=(ret.sum() - ret.max()) / inv if inv else np.nan)


rows = []
for pn, names in PORT.items():
    sa, sb = port_score(A, names), port_score(B, names)
    rows.append(dict(組み合わせ=pn, 点数=sa["点数"] / sa["R"], 発見的中率=sa["的中"] / sa["R"], 発見回収率=sa["回収率"], 確認的中率=sb["的中"] / sb["R"], 確認回収率=sb["回収率"], 確認最大1本除く=sb["最大1本除く"]))
    for lab in BLAB:
        sa, sb = port_score(A, names, A["band"] == lab), port_score(B, names, B["band"] == lab)
        rows.append(dict(組み合わせ=f"   帯{lab}", 点数=sa["点数"] / max(sa["R"], 1), 発見的中率=sa["的中"] / max(sa["R"], 1), 発見回収率=sa["回収率"], 確認的中率=sb["的中"] / max(sb["R"], 1), 確認回収率=sb["回収率"], 確認最大1本除く=sb["最大1本除く"]))
print(pd.DataFrame(rows).to_string(index=False, formatters={**FMT, "点数": "{:.1f}".format}))

print("\n===== ④ 5種以上の採用 =====")
single = [(score(A, n)["回収率"], n) for n in NAMES if score(A, n)["的中"] >= 100 and not n.startswith("比較")]
single.sort(reverse=True)
top5 = [n for _, n in single[:5]]
print("発見用の単独回収率 上位5券種:", " / ".join(f"{n} {r:.1%}" for r, n in single[:5]))
for lab, names in (("束ね(全レース)", top5),):
    sa, sb = port_score(A, names), port_score(B, names)
    print(f"  {lab}: 1Rあたり{sa['点数'] / sa['R']:.1f}点 発見 的中{sa['的中']}/{sa['R']} 回収率{sa['回収率']:.1%} / 確認 的中{sb['的中']}/{sb['R']} 回収率{sb['回収率']:.1%}(最大1本除く{sb['最大1本除く']:.1%})")
print("発見用の(券種×区分)上位5マスを束ねる(マスに該当するレースだけ買う):")
for _, c in C.head(5).iterrows():
    print(f"  {c['買い目']}×{c['軸']}{c['区分']}")
retA = np.zeros(len(A)); invA = 0; retB = np.zeros(len(B)); invB = 0
for _, c in C.head(5).iterrows():
    if c["軸"] == "帯":
        ma = (A["band"] == c["区分"]).values
    else:
        col = AX.get(c["軸"]) or f"prob:{c['買い目']}"
        q = np.quantile(A[col], [.25, .5, .75]); edges = [-np.inf, *q, np.inf]
        ma = (pd.cut(A[col], edges, labels=["Q1(低)", "Q2", "Q3", "Q4(高)"]) == c["区分"]).values
    mb = c["gb"].values
    retA += np.where(ma, A[f"ret:{c['買い目']}"].values, 0); invA += (A[f"n:{c['買い目']}"].values * ma).sum() * 100
    retB += np.where(mb, B[f"ret:{c['買い目']}"].values, 0); invB += (B[f"n:{c['買い目']}"].values * mb).sum() * 100
print(f"  発見 投資{invA:,.0f} 回収率{retA.sum() / invA:.1%} / 確認 投資{invB:,.0f} 的中{(retB > 0).sum()}R 回収率{retB.sum() / invB:.1%}(最大1本除く{(retB.sum() - retB.max()) / invB:.1%})")

print("\n===== 参考: 確認用の月別(上位3券種・全レース) =====")
for n in top5[:3]:
    print(f"  {n}: " + " / ".join(f"{m[4:]}月 {score(g, n)['回収率']:.0%}({len(g)}R)" for m, g in B.groupby("month")))
print(f"\n判定: 合格マス {int((SEL['合格'] == '○').sum()) if len(SEL) else 0} / 10")
