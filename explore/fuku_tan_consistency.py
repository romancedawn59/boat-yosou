"""3連複 × 3連単 の値付けの食い違い(市場対市場)の検証。

boat.db を読み取り専用で開き、確定オッズ(odds_final)で
  P_fuku = 0.75 / 3連複オッズ
  P_tan  = Σ 0.75 / 3連単オッズ(該当6並び)
  R      = P_fuku / P_tan
を 3艇の組ごとに求め、分布と「安い方の券種を買った場合」の回収率を出す。
払戻は payouts の実払戻。上限なし。

実行: py -X utf8 explore/fuku_tan_consistency.py
出力: 標準出力 + explore/out/fuku_tan_groups.csv(組ごとの明細)
"""
from __future__ import annotations

import csv
import itertools
import os
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import dataclass

DB = "file:Y:/マイドライブ/boat/boat.db?mode=ro"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
THRESHOLDS = (0.10, 0.20, 0.33, 0.50)
STAKE = 200.0

VENUES = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
          7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
          13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
          19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}


@dataclass
class Group:
    race_id: str
    date: str
    month: str
    venue: int
    race_no: int
    boats: tuple[int, int, int]
    fuku_odds: float
    tan_odds: dict[str, float]
    p_fuku: float
    p_tan: float
    r: float
    fuku_rank: int = 0
    pay_fuku: float = 0.0   # 3連複 200円買いの払戻
    pay_tan: float = 0.0    # 3連単6並び(オッズ逆数比例・計200円)の払戻
    hit: bool = False


def rank_band(rank: int) -> str:
    if rank <= 3:
        return "1-3位"
    if rank <= 8:
        return "4-8位"
    if rank <= 14:
        return "9-14位"
    return "15-20位"


def rno_band(rno: int) -> str:
    return "1-4R" if rno <= 4 else ("5-8R" if rno <= 8 else "9-12R")


def load(con: sqlite3.Connection) -> tuple[list[Group], dict[str, int]]:
    c = con.cursor()
    ex: dict[str, int] = defaultdict(int)
    full = {r for (r,) in c.execute(
        "select race_id from odds_final group by race_id "
        "having sum(bet_type='3連単')=120 and sum(bet_type='3連複')=20")}
    partial = {r for (r,) in c.execute("select distinct race_id from odds_final")} - full
    ex["レース除外: 3連単120+3連複20がそろわない"] = len(partial)

    races = {r[0]: r[1:] for r in c.execute("select race_id,date,venue_code,race_no from races")}
    odds: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: {"3連単": {}, "3連複": {}})
    for rid, bt, comb, o in c.execute("select race_id,bet_type,combination,odds from odds_final"):
        if rid in full:
            odds[rid][bt][comb] = o
    pays: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: {"3連単": {}, "3連複": {}})
    for rid, bt, comb, amt in c.execute(
            "select race_id,bet_type,combination,amount_yen from payouts "
            "where bet_type in ('3連単','3連複')"):
        if rid in full:
            pays[rid][bt][comb] = amt
    # 返還艇: 着順なし かつ (ST負=フライング / STなし=出遅れ・直前欠場)。
    # 着順なし・ST正(レース中の失格・転覆等)は返還しない。
    refund: dict[str, set[int]] = defaultdict(set)
    for rid, lane, arr, st in c.execute("select race_id,lane,arrival_order,st_time from results"):
        if rid in full and arr is None and (st is None or st < 0):
            refund[rid].add(lane)

    groups: list[Group] = []
    for rid in sorted(full):
        if not pays[rid]["3連単"] or not pays[rid]["3連複"]:
            ex["レース除外: 3連単/3連複の払戻なし(不成立・特払い等)"] += 1
            continue
        date, venue, rno = races[rid]
        rg: list[Group] = []
        for boats in itertools.combinations(range(1, 7), 3):
            fo = odds[rid]["3連複"].get("=".join(map(str, boats)))
            perms = ["-".join(map(str, p)) for p in itertools.permutations(boats)]
            to = {p: odds[rid]["3連単"].get(p) for p in perms}
            if refund[rid] & set(boats):
                ex["組除外: 返還艇を含む"] += 1
                continue
            if not fo or fo <= 0 or any((v is None or v <= 0) for v in to.values()):
                ex["組除外: オッズ欠損・0"] += 1
                continue
            p_f = 0.75 / fo
            p_t = sum(0.75 / v for v in to.values())
            g = Group(rid, date, date[:7], venue, rno, boats, fo, to, p_f, p_t, p_f / p_t)
            # 3連複200円
            g.pay_fuku = STAKE / 100 * pays[rid]["3連複"].get("=".join(map(str, boats)), 0)
            # 3連単6並び: 賭け金はオッズ逆数比例で合計200円(端数のまま・理論値)
            inv = {p: 1 / v for p, v in to.items()}
            s = sum(inv.values())
            g.pay_tan = sum(STAKE * inv[p] / s / 100 * pays[rid]["3連単"].get(p, 0) for p in perms)
            g.hit = g.pay_fuku > 0 or g.pay_tan > 0
            rg.append(g)
        # 3連複の人気順位(レース内・残った組の中でオッズの低い順)
        for i, g in enumerate(sorted(rg, key=lambda x: x.fuku_odds), 1):
            g.fuku_rank = i
        groups.extend(rg)
    ex["対象レース数"] = len({g.race_id for g in groups})
    return groups, ex


def q(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def dist_row(label: str, gs: list[Group]) -> str:
    rs = [g.r for g in gs]
    if not rs:
        return f"{label:<10} 0"
    big = sum(abs(r - 1) >= 0.33 for r in rs)
    up = sum(r - 1 >= 0.33 for r in rs)
    return (f"{label:<10}{len(rs):>7} {q(rs,.05):6.3f} {q(rs,.25):6.3f} {statistics.median(rs):6.3f} "
            f"{q(rs,.75):6.3f} {q(rs,.95):6.3f} {big:>6} {big/len(rs)*100:6.2f}% "
            f"(R>1.33:{up} / R<0.67:{big-up})")


DIST_HEAD = f"{'区分':<10}{'組数':>7} {'5%':>6} {'25%':>6} {'中央':>6} {'75%':>6} {'95%':>6} {'|R-1|≥.33':>7} {'割合':>7}"


def buy(g: Group) -> tuple[float, str]:
    """安い方の券種を買った払戻。R>1→3連単6並び、R<1→3連複。"""
    return (g.pay_tan, "単") if g.r > 1 else (g.pay_fuku, "複")


def other(g: Group) -> float:
    return g.pay_fuku if g.r > 1 else g.pay_tan


def roi_row(label: str, gs: list[Group]) -> str:
    n = len(gs)
    if n == 0:
        return f"{label:<14}{0:>7}"
    pays = [buy(g)[0] for g in gs]
    hits = sum(p > 0 for p in pays)
    inv = n * STAKE
    ret = sum(pays)
    top = max(pays)
    other_ret = sum(other(g) for g in gs)
    n_tan = sum(g.r > 1 for g in gs)
    return (f"{label:<14}{n:>7}{hits:>6}{inv:>11,.0f}{ret:>12,.0f}{ret/inv*100:>8.1f}%"
            f"{(ret-top)/inv*100:>9.1f}%{other_ret/inv*100:>9.1f}%   単{n_tan}/複{n-n_tan}")


ROI_HEAD = (f"{'区分':<14}{'購入組':>7}{'的中':>6}{'投資':>11}{'払戻':>12}{'回収率':>9}"
            f"{'最大1本除':>9}{'逆側':>9}")


def split(gs: list[Group], key) -> dict[str, list[Group]]:
    d: dict[str, list[Group]] = defaultdict(list)
    for g in gs:
        d[key(g)].append(g)
    return d


def main() -> None:
    con = sqlite3.connect(DB, uri=True, timeout=120)
    groups, ex = load(con)
    con.close()

    rids = {g.race_id for g in groups}
    dates = sorted({g.date for g in groups})
    print("=" * 100)
    print("■ 対象")
    for k, v in ex.items():
        print(f"  {k}: {v}")
    print(f"  対象組数: {len(groups)}  期間: {dates[0]} 〜 {dates[-1]} ({len(dates)}日)")
    print("  月別レース数:", {m: len({g.race_id for g in v}) for m, v in sorted(split(groups, lambda g: g.month).items())})
    vc = split(groups, lambda g: g.venue)
    print("  場別レース数:", {VENUES[v]: len({g.race_id for g in gs}) for v, gs in sorted(vc.items())})
    rc = split(groups, lambda g: rno_band(g.race_no))
    print("  R番号帯レース数:", {k: len({g.race_id for g in v}) for k, v in sorted(rc.items())})
    # 検算: レース内で P_fuku と P_tan の合計
    sf = defaultdict(float); st = defaultdict(float)
    for g in groups:
        sf[g.race_id] += g.p_fuku; st[g.race_id] += g.p_tan
    print(f"  検算 レース内ΣP_fuku 中央値 {statistics.median(sf.values()):.3f} / ΣP_tan 中央値 {statistics.median(st.values()):.3f}"
          "(返還・欠損の組を除いたレースを含む)")

    print("\n" + "=" * 100)
    print("■ 出力1: R の分布")
    print(DIST_HEAD)
    print(dist_row("全体", groups))
    print("-- 3連複人気順位帯")
    for k in ("1-3位", "4-8位", "9-14位", "15-20位"):
        print(dist_row(k, [g for g in groups if rank_band(g.fuku_rank) == k]))
    print("-- レース番号帯")
    for k, v in sorted(rc.items()):
        print(dist_row(k, v))
    print("-- 場別")
    for v, gs in sorted(vc.items()):
        print(dist_row(VENUES[v], gs))
    print("-- 月別")
    for m, gs in sorted(split(groups, lambda g: g.month).items()):
        print(dist_row(m, gs))

    print("\n" + "=" * 100)
    print("■ 出力2: 安い方の券種を買った場合(1組200円)  ※逆側=同じ組で高い方の券種を買った回収率")
    for thr in THRESHOLDS:
        sel = [g for g in groups if abs(g.r - 1) >= thr]
        print(f"\n--- 閾値 |R-1| ≥ {thr:.2f}")
        print(ROI_HEAD)
        print(roi_row("全体", sel))
        print(roi_row(" うちR>1(単買)", [g for g in sel if g.r > 1]))
        print(roi_row(" うちR<1(複買)", [g for g in sel if g.r < 1]))
        for k in ("1-4R", "5-8R", "9-12R"):
            print(roi_row(k, [g for g in sel if rno_band(g.race_no) == k]))
        for m, gs in sorted(split(sel, lambda g: g.month).items()):
            print(roi_row(m, gs))
        for k in ("1-3位", "4-8位", "9-14位", "15-20位"):
            print(roi_row("複人気" + k, [g for g in sel if rank_band(g.fuku_rank) == k]))
    for thr in THRESHOLDS:
        sel = [g for g in groups if abs(g.r - 1) >= thr]
        print(f"\n--- 場別 閾値 |R-1| ≥ {thr:.2f}")
        print(ROI_HEAD)
        for v, gs in sorted(split(sel, lambda g: g.venue).items()):
            print(roi_row(VENUES[v], gs))

    print("\n" + "=" * 100)
    print("■ 出力3: 比較用(全組を片側だけで買う・1組200円)")
    inv = len(groups) * STAKE
    pf = sum(g.pay_fuku for g in groups)
    pt = sum(g.pay_tan for g in groups)
    hits = sum(g.hit for g in groups)
    print(f"  全組 {len(groups)} 組 / 的中 {hits}")
    print(f"  3連複だけ : 投資 {inv:,.0f} 払戻 {pf:,.0f} 回収率 {pf/inv*100:.1f}%")
    print(f"  3連単6並び: 投資 {inv:,.0f} 払戻 {pt:,.0f} 回収率 {pt/inv*100:.1f}%")
    cheap = sum(buy(g)[0] for g in groups)
    print(f"  全組で安い方(閾値0): 回収率 {cheap/inv*100:.1f}%  / 高い方: {sum(other(g) for g in groups)/inv*100:.1f}%")
    print("  -- R の階級別(両券種の回収率)")
    bins = [0, 0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.2, 1.33, 1.5, 2.0, 99]
    print(f"  {'R':<12}{'組数':>7}{'的中':>6}{'複回収':>9}{'単回収':>9}{'複・最大除':>11}{'単・最大除':>11}")
    for lo, hi in zip(bins, bins[1:]):
        gs = [g for g in groups if lo <= g.r < hi]
        if not gs:
            continue
        i = len(gs) * STAKE
        f = [g.pay_fuku for g in gs]; t = [g.pay_tan for g in gs]
        print(f"  {lo:.2f}-{hi:<7.2f}{len(gs):>7}{sum(g.hit for g in gs):>6}{sum(f)/i*100:>8.1f}%{sum(t)/i*100:>8.1f}%"
              f"{(sum(f)-max(f))/i*100:>10.1f}%{(sum(t)-max(t))/i*100:>10.1f}%")

    print("\n" + "=" * 100)
    print("■ |R-1| 上位10件")
    top = sorted(groups, key=lambda g: abs(g.r - 1), reverse=True)[:10]
    for g in top:
        tan = " ".join(f"{p}:{o:g}" for p, o in sorted(g.tan_odds.items()))
        side = "単6並び" if g.r > 1 else "3連複"
        print(f"  {g.date} {VENUES[g.venue]} {g.race_no}R 組{'='.join(map(str, g.boats))} R={g.r:.3f} "
              f"複{g.fuku_odds:g}倍(複人気{g.fuku_rank}位) P複={g.p_fuku:.4f} P単={g.p_tan:.4f}")
        print(f"      単: {tan}")
        print(f"      安い方={side} 的中={'○' if g.hit else '×'} 払戻(200円) 複{g.pay_fuku:,.0f} 単{g.pay_tan:,.0f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "fuku_tan_groups.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["race_id", "date", "venue", "race_no", "group", "fuku_odds", "fuku_rank",
                    "p_fuku", "p_tan", "R", "hit", "pay_fuku200", "pay_tan200"])
        for g in groups:
            w.writerow([g.race_id, g.date, VENUES[g.venue], g.race_no, "=".join(map(str, g.boats)),
                        g.fuku_odds, g.fuku_rank, f"{g.p_fuku:.6f}", f"{g.p_tan:.6f}", f"{g.r:.6f}",
                        int(g.hit), f"{g.pay_fuku:.0f}", f"{g.pay_tan:.2f}"])


if __name__ == "__main__":
    main()
