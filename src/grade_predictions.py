"""当日の予想(picks JSON)を確定結果で採点し、通算成績ページを更新するCLI

    python grade_predictions.py             # 今日分を採点
    python grade_predictions.py 2026-07-08  # 日付指定

- A/B/Cは各点100円の均等買いとして採点(通算成績の見える化用)
- 予想屋kenはポートフォリオの実額で採点(全レース、本命/超混戦/要注目の内訳つき)
- 配信前に締切が過ぎていたレースは買えないので成績から外し、lateに別記する
- 結果は docs用の ledger.json に日次追記(再実行時は同日を上書き=冪等)
- stats.html(通算成績ページ)を再生成する
"""
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Sequence

import db
from config import DB_PATH, JST, PROJECT_DIR, PURCHASE_RECORD_SINCE, VENUE_NAMES, jst_today
from publish_time import load_publish_times, mark_late

SITE_DIR = PROJECT_DIR / "reports" / "site"
DATA_DIR = SITE_DIR / "data"

PREDICTOR_LABELS = {
    "a": "A 石橋渡",
    "b": "B 山田三連単",
    "c": "C 勝万舟",
    "ken": "予想屋ken(全レース)",
    "ken_hon": "ken 本命(理想)",
    "ken_konsen": "ken 超混戦(理想)",
    "ken_jissai": "ken 実際(実購入)",
    "ken_extra": "ken 推奨外(自己判断)",
    "ken_jun": "ken 要注目(観測・購入なし)",
}

RECOMMENDED = ("本命", "超混戦")           # 推奨(購入対象)のラベル
NO_RECORD_REASON = "購入記録なし(紙上)"


def _zero():
    return {"stake": 0, "ret": 0, "races": 0, "hits": 0}


def load_purchase_gaps() -> list:
    """購入できなかったレースの理由ログ(docs/data/purchase_gaps.json)。

    形式(手動編集。ケンさんの報告を受けてClaudeが追記する):
    - {"date": "2026-07-20", "venue": "平和島", "race_no": 4, "reason": "クリックミス"}
    - {"date": "2026-07-21", "before": "10:30", "reason": "寝坊"}
      (その日の締切がbeforeより前の購入対象すべてに適用)
    メンテナンス(config.PURCHASE_BLACKOUTS)はpicksのbuyable=Falseで自動判定され、
    このファイルには書かない。
    """
    path = DATA_DIR / "purchase_gaps.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def load_purchases() -> list:
    """配信プランどおりに買ったレースの記録(docs/data/purchases.json)。

    形式: {"date": "2026-09-18", "venue": "江戸川", "race_no": 6, "source": "本人申告"}
    買い目と金額はpicksのプランから計算する。プランを変えて買った分は
    extra_purchases.jsonに書く。PURCHASE_RECORD_SINCE以降はここに無ければ未購入扱い。
    """
    path = DATA_DIR / "purchases.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def load_extra_purchases() -> list:
    """推奨外に自己判断で買ったレースの記録(docs/data/extra_purchases.json)。

    形式: {"date": "2026-07-21", "venue": "桐生", "race_no": 5,
           "stake": 2000, "ret": 5000, "note": "自己判断"}
    推奨レースは買い目が分かるので払戻を自動計算するが、こちらは買い目が不明なため
    投資額と払戻額をケンさんの報告どおりに記録する(ret=0なら全外れ)。
    当たりは "lines": [{"label": "3連複 1=2=3（200円）", "payout": 1000}] も書く
    (確定申告で当たり券の購入額を引くため。無い場合は購入額0円として集計される)。
    レースが特定できない場合はrace_noをnullにする。
    実キャッシュ(ken_jissai)に合算し、内訳をken_extraで別に持つ。
    """
    path = DATA_DIR / "extra_purchases.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def gap_reason(race: dict, gaps: list) -> str | None:
    """このレースが「買えなかった/買わなかった」ならその理由を返す(実際から除外)。

    優先順位: メンテ等の自動判定(buyable=False) → 手動の理由ログ。
    理想(本命/超混戦のラベル)には影響しない=理想と実際の分離。
    """
    if not race.get("buyable", True):
        return "メンテナンス"
    for g in gaps:
        if g.get("date") != race.get("_date"):
            continue
        if "before" in g:
            # 締切時刻は採点時に付ける(_mark_late)。
            # ここが空のままだと時刻指定の一括除外が黙って無効化され、買っていない
            # レースが実キャッシュに混ざる(2026-07-20に実際に起きた事故)
            deadline = race.get("_deadline") or ""
            if deadline and deadline[11:16] < g["before"]:
                return g.get("reason", "理由不明")
        elif (g.get("venue") == VENUE_NAMES.get(race["venue_code"])
              and g.get("race_no") == race["race_no"]):
            return g.get("reason", "理由不明")
    return None


def is_recorded(race: dict, purchases: list) -> bool:
    """購入記録(purchases.json)にあるレースか"""
    return any(p["date"] == race["_date"] and p["race_no"] == race["race_no"]
               and p["venue"] == VENUE_NAMES.get(race["venue_code"]) for p in purchases)


def actual_status(race: dict, gaps: list, purchases: list) -> tuple[list[str], str | None]:
    """(実際側で加算するキー, 推奨レースを買っていない場合の理由)を返す。

    推奨レース(本命/超混戦)の購入はken_jissaiだけ、それ以外のプラン購入は
    自己判断なのでken_extraにも載せる。
    """
    recommended = race["shobusho"] in RECOMMENDED
    if race["_date"] >= PURCHASE_RECORD_SINCE:
        if is_recorded(race, purchases):
            return ["ken_jissai"] if recommended else ["ken_jissai", "ken_extra"], None
        return [], (gap_reason(race, gaps) or NO_RECORD_REASON) if recommended else None
    if not recommended:
        return [], None
    reason = gap_reason(race, gaps)
    return (["ken_jissai"], None) if reason is None else ([], reason)


def _mark_late(picks: dict, conn) -> str:
    """各レースに締切と「配信前に締切が過ぎていたか」を付け、配信時刻を返す"""
    deadlines = dict(conn.execute(
        "SELECT race_id, deadline_time FROM races WHERE date = ?", (picks["date"],)))
    return mark_late(picks, deadlines, load_publish_times(DATA_DIR))


def late_summary(picks: dict, conn) -> dict:
    """成績から外したレースの記録。結果が出た数と、推奨レースだけは買えていた場合の収支"""
    late = {"published_at": _mark_late(picks, conn), "races": 0, "recommended": []}
    for race in picks["races"]:
        if not race["_late"]:
            continue
        payout = {(bt, comb): amt for bt, comb, amt in conn.execute(
            "SELECT bet_type, combination, amount_yen FROM payouts WHERE race_id = ?",
            (race["race_id"],))}
        if not payout:
            continue
        late["races"] += 1
        if race["shobusho"] in RECOMMENDED and race["ken"]:
            late["recommended"].append({
                "venue": VENUE_NAMES.get(race["venue_code"]), "race_no": race["race_no"],
                "shobusho": race["shobusho"], "stake": sum(y for _, _, y, _ in race["ken"]),
                "ret": sum(payout.get((bt, comb), 0) * y // 100
                           for bt, comb, y, _ in race["ken"])})
    return late


def grade_day(picks: dict, conn) -> tuple[dict, list] | tuple[None, list]:
    """1日分のpicksを採点。(集計, 取りこぼし明細)。結果未確定ならNone。

    配信前に締切が過ぎていたレースは理想とA/B/Cに数えず、取りこぼしにもしない。
    実際側は購入の記録が正本なので、記録があればそのまま数える。

    理想=本命/超混戦の全レース(ken_hon/ken_konsen)。買う買わないと無関係の固定値。
    実際=実キャッシュ(ken_jissai)。推奨レースのうち買えた分+推奨外の自己判断買い
    (ken_extra)の合算。買えなかった分は取りこぼしとして理由つきで返す。
    PURCHASE_RECORD_SINCEより前の既定は「言及がなければ推奨どおり買った」
    (ユーザー運用・2026-07-21確認)、以降は「記録がなければ買っていない」。
    """
    gaps_log = load_purchase_gaps()
    purchases = load_purchases()
    day = {k: _zero() for k in PREDICTOR_LABELS}
    gap_detail = []
    graded_races = 0
    _mark_late(picks, conn)

    for race in picks["races"]:
        rid = race["race_id"]
        payout = {(bt, comb): amt for bt, comb, amt in conn.execute(
            "SELECT bet_type, combination, amount_yen FROM payouts WHERE race_id = ?", (rid,))}
        if not payout:
            continue  # 未確定 or 中止
        graded_races += 1

        for key in ("a", "b", "c") if not race["_late"] else ():
            s = day[key]
            s["races"] += 1
            ret = sum(payout.get((bt, comb), 0) for bt, comb, _p in race[key])
            s["stake"] += 100 * len(race[key])
            s["ret"] += ret
            s["hits"] += 1 if ret else 0

        ken = race["ken"]
        if ken:
            stake = sum(y for _, _, y, _ in ken)
            ret = sum(payout.get((bt, comb), 0) * y // 100 for bt, comb, y, _ in ken)
            race["_date"] = picks["date"]
            keys = [] if race["_late"] else ["ken"] + (
                ["ken_hon"] if race["shobusho"] == "本命"
                else ["ken_konsen"] if race["shobusho"] == "超混戦"
                else ["ken_jun"] if race["shobusho"] in ("準", "要注目") else []
            )
            actual_keys, reason = actual_status(race, gaps_log, purchases)
            keys += actual_keys
            if reason is not None and not race["_late"]:
                gap_detail.append({
                    "venue": VENUE_NAMES.get(race["venue_code"]),
                    "race_no": race["race_no"], "reason": reason,
                    "stake": stake, "ret": ret,  # 理想上の収支(買えていたら)
                })
            for key in keys:
                s = day[key]
                s["races"] += 1
                s["stake"] += stake
                s["ret"] += ret
                s["hits"] += 1 if ret else 0

    # 推奨外の自己判断買い(報告ベース)。実キャッシュに合算し内訳も残す
    extra_added = 0
    for e in load_extra_purchases():
        if e.get("date") != picks["date"]:
            continue
        stake, ret = int(e.get("stake", 0)), int(e.get("ret", 0))
        for key in ("ken_jissai", "ken_extra"):
            s = day[key]
            s["races"] += 1
            s["stake"] += stake
            s["ret"] += ret
            s["hits"] += 1 if ret else 0
        extra_added += 1

    if graded_races == 0 and extra_added == 0:
        return None, []
    return day, gap_detail


def _chaku(payout: dict) -> str:
    """払戻の3連単キーからそのレースの決着(1着-2着-3着)を拾う"""
    for bt, comb in payout:
        if bt == "3連単":
            return comb
    return "?"


def _extra_hit(extra: dict, conn) -> dict:
    """推奨外の自己判断買いの的中明細(成績ページと確定申告の集計用)"""
    code = next((c for c, name in VENUE_NAMES.items() if name == extra["venue"]), None)
    chaku = "?"
    if code and extra.get("race_no"):
        rid = db.make_race_id(extra["date"], code, extra["race_no"])
        chaku = _chaku({(bt, comb): None for bt, comb in conn.execute(
            "SELECT bet_type, combination FROM payouts WHERE race_id = ?", (rid,))})
    return {"date": extra["date"], "venue": extra["venue"], "race_no": extra.get("race_no"),
            "chaku": chaku, "stake": int(extra["stake"]), "ret": int(extra["ret"]),
            "lines": extra.get("lines")
            or [{"label": "自己判断(買い目の内訳なし)", "payout": int(extra["ret"])}]}


def collect_hits(picks: dict, conn, day_iso: str) -> dict:
    """1日分のpicksから、各予想者が「的中した(払戻があった)」レースの明細を集める。

    返り値: {predictor_key: [ {date,venue,race_no,chaku,stake,ret,lines:[{label,payout}]} ]}
    A/B/Cは各点100円換算、kenはポートフォリオ実額で払戻を計算する。
    """
    gaps_log = load_purchase_gaps()
    purchases = load_purchases()
    hits = {k: [] for k in PREDICTOR_LABELS}
    _mark_late(picks, conn)

    for race in picks["races"]:
        rid = race["race_id"]
        payout = {(bt, comb): amt for bt, comb, amt in conn.execute(
            "SELECT bet_type, combination, amount_yen FROM payouts WHERE race_id = ?", (rid,))}
        if not payout:
            continue
        base = {
            "date": day_iso,
            "venue": VENUE_NAMES.get(race["venue_code"], str(race["venue_code"])),
            "race_no": race["race_no"],
            "chaku": _chaku(payout),
        }

        for key in ("a", "b", "c") if not race["_late"] else ():
            lines, ret = [], 0
            for bt, comb, _p in race[key]:
                amt = payout.get((bt, comb), 0)
                if amt:
                    lines.append({"label": f"{bt} {comb}", "payout": amt})
                    ret += amt
            if ret:
                hits[key].append({**base, "stake": 100 * len(race[key]), "ret": ret, "lines": lines})

        ken = race["ken"]
        if ken:
            stake = sum(y for _, _, y, _ in ken)
            # 自信ポイント(モデルの発生確率)。オッズを見ない設計なので、
            # 「自信X%と言った目が実際いくら付いたか」を的中のたびに記録して
            # 較正を継続監視する(2026-07-21ケンさん指示)。旧日のpicksには無い
            confs = race.get("ken_conf") or []
            lines, ret = [], 0
            for i, (bt, comb, y, _) in enumerate(ken):
                amt = payout.get((bt, comb), 0)
                if amt:
                    r = amt * y // 100
                    line = {"label": f"{bt} {comb}（{y}円）", "payout": r}
                    if i < len(confs) and confs[i]:
                        line["conf"] = confs[i]          # 自信(発生確率)
                        line["odds"] = amt / 100         # 実際の配当(倍)
                        line["implied"] = 0.75 / confs[i]  # 自信から逆算した想定配当
                    lines.append(line)
                    ret += r
            if ret:
                detail = {**base, "stake": stake, "ret": ret, "lines": lines}
                sub = ("ken_hon" if race["shobusho"] == "本命"
                       else "ken_konsen" if race["shobusho"] == "超混戦"
                       else "ken_jun" if race["shobusho"] in ("準", "要注目") else None)
                for key in ("ken", sub) if not race["_late"] else ():
                    if key:
                        hits[key].append(detail)
                race["_date"] = day_iso
                for key in actual_status(race, gaps_log, purchases)[0]:
                    hits[key].append(detail)  # 実際に買った的中

    for e in load_extra_purchases():
        if e.get("date") == day_iso and int(e.get("ret", 0)):
            detail = _extra_hit(e, conn)
            hits["ken_jissai"].append(detail)
            hits["ken_extra"].append(detail)

    return hits


def load_ledger() -> list:
    path = DATA_DIR / "ledger.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def save_ledger(ledger: list) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "ledger.json").write_text(
        json.dumps(ledger, ensure_ascii=False, indent=1), encoding="utf-8")


# ビューワーに表示する日数(3日+今日=4日)。ledger.jsonのログ自体は全期間保存する
SHOW_DAYS = 4


def merge_entry(ledger: list[dict], entry: dict) -> list[dict]:
    """1日分を差し替えて日付順に返す。採点できたレースが減る場合は元の採点を残す"""
    old = next((e for e in ledger if e["date"] == entry["date"]), None)
    if old and graded_races(old) > graded_races(entry):
        print(f"{entry['date']}: 採点できたレースが前回より少ないため、前回の採点を残します。")
        return ledger
    return sorted([e for e in ledger if e is not old] + [entry], key=lambda e: e["date"])


def graded_races(entry: dict) -> int:
    """採点できたレース数(Aは全レースを買う想定。配信前に締切が過ぎて外した分も含む)"""
    return entry["stats"]["a"]["races"] + entry.get("late", {}).get("races", 0)


def ungraded_dates(ledger: list[dict], today: str) -> list[str]:
    """予想を配信したのに採点が無い過去の日"""
    published = {p.stem.removeprefix("picks_") for p in DATA_DIR.glob("picks_*.json")}
    return sorted(d for d in published - {e["date"] for e in ledger} if d < today)


def grade_date(d: str, conn) -> dict | None:
    """指定日を採点してledgerの1日分を返す。結果が1件も無ければNone"""
    picks = json.loads((DATA_DIR / f"picks_{d}.json").read_text(encoding="utf-8"))
    day, gaps = grade_day(picks, conn)
    if day is None:
        return None
    return {"date": d, "stats": day, "hits": collect_hits(picks, conn, d),
            "gaps": gaps,  # 取りこぼし(理想と実際の差・理由つき)
            "late": late_summary(picks, conn)}


def save_results(ledger: list[dict]) -> None:
    """ledger.jsonと通算成績ページを書き出す"""
    save_ledger(ledger)
    missing = ungraded_dates(ledger, jst_today().isoformat())
    (SITE_DIR / "stats.html").write_text(render_stats(ledger, missing), encoding="utf-8")


def render_stats(ledger: list, ungraded: Sequence[str] = ()) -> str:
    # 表示専用の生成時刻(JST)。採点結果そのものには影響しない
    updated = datetime.now(JST).strftime("%Y-%m-%d %H:%M")
    totals = {k: _zero() for k in PREDICTOR_LABELS}
    for entry in ledger:
        for k, s in entry["stats"].items():
            if k not in totals:
                continue
            for f in ("stake", "ret", "races", "hits"):
                totals[k][f] += s[f]

    # 表示対象の日付(新しい順に最大SHOW_DAYS日)。通算成績の合計は全期間のまま
    recent = set(sorted({e["date"] for e in ledger}, reverse=True)[:SHOW_DAYS])

    # 各予想者の「的中(払戻あり)レース」明細を表示対象日ぶん集約(新しい順)
    all_hits = {k: [] for k in PREDICTOR_LABELS}
    for entry in ledger:
        if entry["date"] not in recent:
            continue
        for k, lst in entry.get("hits", {}).items():
            if k in all_hits:
                all_hits[k].extend(lst)
    for k in all_hits:
        all_hits[k].sort(key=lambda h: (h["date"], h["venue"], h["race_no"]), reverse=True)

    # 予想者ごとの「的中があった日」一覧(その日の損益・的中レース数つき、新しい順)。
    # 損益はその日そのレースだけでなく、その予想者のその日全体(ret-stake)。
    day_pnl = {k: {} for k in PREDICTOR_LABELS}
    for entry in ledger:
        for k, s in entry.get("stats", {}).items():
            if k in day_pnl:
                day_pnl[k][entry["date"]] = s["ret"] - s["stake"]
    days = {k: [] for k in PREDICTOR_LABELS}
    for k in PREDICTOR_LABELS:
        counts = {}
        for h in all_hits[k]:
            counts[h["date"]] = counts.get(h["date"], 0) + 1
        days[k] = sorted(
            ({"date": d, "n": n, "pnl": day_pnl[k].get(d, 0)} for d, n in counts.items()),
            key=lambda x: x["date"], reverse=True)

    def row(key, label, s, highlight=False):
        if s["races"] == 0:
            return ""
        roi = s["ret"] / s["stake"] if s["stake"] else 0
        n_hit = len(days.get(key, []))
        cls = "row hl" if highlight else "row"
        color = "pos" if s["ret"] >= s["stake"] else "neg"
        arrow = f"<span class='arrow'>›</span>" if n_hit else ""
        return (f"<tr class='{cls}' data-key='{key}'><td>{label}{arrow}</td>"
                f"<td class='num'>{s['races']:,}</td>"
                f"<td class='num'>{s['hits'] / s['races']:.1%}</td>"
                f"<td class='num {color}'>{roi:.1%}</td>"
                f"<td class='num {color}'>{s['ret'] - s['stake']:+,}円</td></tr>")

    # 推奨外(自己判断)は報告があった時だけの枠。0件の間は行を出さない
    total_rows = "".join(
        row(k, PREDICTOR_LABELS[k], totals[k], highlight=k.startswith("ken"))
        for k in PREDICTOR_LABELS
        if not (k == "ken_extra" and totals[k]["races"] == 0)
    )

    hits_json = json.dumps(all_hits, ensure_ascii=False)
    days_json = json.dumps(days, ensure_ascii=False)
    labels_json = json.dumps(PREDICTOR_LABELS, ensure_ascii=False)

    daily_rows = []
    for entry in sorted(ledger, key=lambda e: e["date"], reverse=True)[:SHOW_DAYS]:
        hon = entry["stats"].get("ken_hon", _zero())
        kon = entry["stats"].get("ken_konsen", _zero())
        ideal = {k: hon[k] + kon[k] for k in hon}          # 理想=本命+超混戦の推奨全部
        jissai = entry["stats"].get("ken_jissai", ideal)   # 実際=買えた分(旧日は理想=実際)
        pnl = jissai["ret"] - jissai["stake"]
        ipnl = ideal["ret"] - ideal["stake"]
        color = "pos" if pnl >= 0 else "neg"
        icolor = "pos" if ipnl >= 0 else "neg"
        daily_rows.append(
            f"<tr><td>{entry['date']}</td>"
            f"<td class='num'>{jissai['races']}</td>"
            f"<td class='num {color}'>{pnl:+,}円</td>"
            f"<td class='num'>{ideal['races']}</td>"
            f"<td class='num {icolor}'>{ipnl:+,}円</td></tr>")

    # 取りこぼし(理想と実際の差)を理由別に集計
    gap_agg: dict = {}
    gap_recent = []
    for entry in sorted(ledger, key=lambda e: e["date"]):
        for g in entry.get("gaps", []):
            a = gap_agg.setdefault(g["reason"], {"n": 0, "pnl": 0})
            a["n"] += 1
            a["pnl"] += g["ret"] - g["stake"]
            gap_recent.append({**g, "date": entry["date"]})
    if gap_agg:
        gap_rows = "".join(
            f"<tr><td>{reason}</td><td class='num'>{a['n']}</td>"
            f"<td class='num {'pos' if a['pnl'] >= 0 else 'neg'}'>{a['pnl']:+,}円</td></tr>"
            for reason, a in gap_agg.items())
        gap_detail_rows = "".join(
            f"<tr><td>{g['date']}</td><td>{g['venue']}{g['race_no']}R</td><td>{g['reason']}</td>"
            f"<td class='num'>{g['ret'] - g['stake']:+,}円</td></tr>"
            for g in gap_recent[-10:][::-1])
        gap_html = f"""
<div class="card">
  <h2 style="margin-top:0">取りこぼし(理想と実際の差)</h2>
  <table>
    <tr><th>理由</th><th class="num">件数</th><th class="num">買えていた場合の損益</th></tr>
    {gap_rows}
  </table>
  <table style="margin-top:8px">
    <tr><th>日付</th><th>レース</th><th>理由</th><th class="num">理想収支</th></tr>
    {gap_detail_rows}
  </table>
  <p class="note">メンテナンスは自動判定。寝坊・クリックミス等はケンさんの報告で記録
  (docs/data/purchase_gaps.json)。{PURCHASE_RECORD_SINCE}以降は購入記録がある分だけを
  実際に数える(docs/data/purchases.json)。買えなかったレースは実際の成績・税集計に入らない。</p>
</div>"""
    else:
        gap_html = ""

    ungraded_html = (f"<p class='note'>⚠ 採点できていない日: {', '.join(ungraded)}</p>"
                     if ungraded else "")

    late = [e["late"] for e in ledger if e.get("late", {}).get("races")]
    late_html = (f"<p class='note'>配信が遅れ、配信前に締切が過ぎていた"
                 f"{sum(x['races'] for x in late):,}レース"
                 f"(うち本命・超混戦{sum(len(x['recommended']) for x in late)}レース)は、"
                 f"買えないため成績に入れていません。</p>" if late else "")

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>通算成績</title>
<style>
  body {{ font-family: sans-serif; margin: 0; padding: 8px; background: #f6f8fa; }}
  h1 {{ font-size: 1.15rem; margin: 8px 4px; }}
  h2 {{ font-size: 1.0rem; margin: 18px 4px 8px; }}
  .nav {{ display: flex; gap: 6px; flex-wrap: wrap; margin: 4px 0 10px; }}
  .nav a {{ text-decoration: none; font-size: .82rem; padding: 5px 10px; border-radius: 14px;
           background: #fff; color: #0969da; border: 1px solid #d0d7de; }}
  .card {{ background: #fff; border-radius: 10px; padding: 12px; margin-bottom: 12px;
          box-shadow: 0 1px 3px rgba(0,0,0,.12); }}
  table {{ width: 100%; border-collapse: collapse; font-size: .85rem; }}
  th {{ background: #f6f8fa; text-align: left; padding: 6px; border-bottom: 2px solid #d0d7de; }}
  td {{ padding: 6px; border-bottom: 1px solid #eee; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pos {{ color: #1a7f37; font-weight: bold; }}
  .neg {{ color: #cf222e; }}
  tr.hl td {{ background: #d6efff55; }}
  tr.row {{ cursor: pointer; transition: background .12s; }}
  tr.row:hover td {{ background: #eef4ff; }}
  tr.row.active td {{ background: #cfe6ff; }}
  .arrow {{ color: #0969da; font-weight: bold; margin-left: 5px; }}
  .note {{ font-size: .75rem; color: #57606a; margin: 6px 4px; }}
  #hits-card {{ display: none; }}
  #hits-card h2 {{ display: flex; justify-content: space-between; align-items: center; }}
  #hits-close {{ font-size: .8rem; color: #0969da; cursor: pointer; padding: 2px 8px;
                border: 1px solid #d0d7de; border-radius: 12px; background: #fff; }}
  .hit-lines {{ font-size: .8rem; line-height: 1.45; }}
  .hit-lines b {{ color: #1a7f37; }}
  .conf-cmp {{ font-size: .72rem; color: #57606a; }}
  .conf-cmp .pos {{ color: #1a7f37; font-weight: bold; }}
  .conf-cmp .neg {{ color: #cf222e; }}
  tr.day-row {{ cursor: pointer; }}
  tr.day-row:hover td {{ background: #eef4ff; }}
  .back {{ display: inline-block; color: #0969da; cursor: pointer; font-size: .85rem;
          margin-bottom: 10px; }}
  .back:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<h1>通算成績</h1>
<p class="note">最終更新: {updated}(自動採点は毎晩23時台)</p>
<div class="nav">
  <a href="index.html">平和島</a><a href="edogawa.html">江戸川</a>
  <a href="tokoname.html">常滑</a><a href="amagasaki.html">尼崎</a>
  <a href="wakamatsu.html">若松</a>
</div>
<div class="card">
  <h2 style="margin-top:0">予想者別 通算成績(採点開始 {ledger[0]['date'] if ledger else '-'} 〜)</h2>
  {ungraded_html}
  {late_html}
  <table>
    <tr><th>予想者</th><th class="num">レース数</th><th class="num">的中率</th>
        <th class="num">回収率</th><th class="num">損益</th></tr>
    {total_rows}
  </table>
  <p class="note">A/B/Cは1点100円の均等買い換算。予想屋kenはポートフォリオ実額(本命1,400円/超混戦2,000円)。
  水色行がken。実購入は「本命」+「超混戦」(v2)。要注目は観測専用で買わない。
  <b>予想者の行をタップ→日付→その日の当たったレースの順で、的中履歴が見られます</b>
  (表示は直近{SHOW_DAYS}日分。記録自体は全期間保存)。</p>
</div>
<div class="card" id="hits-card">
  <h2 style="margin-top:0"><span id="hits-title"></span><span id="hits-close">閉じる</span></h2>
  <div id="hits-body"></div>
</div>
<div class="card">
  <h2 style="margin-top:0">日別(直近{SHOW_DAYS}日)</h2>
  <table>
    <tr><th>日付</th><th class="num">実際(買えた分)</th><th class="num">実際損益</th>
        <th class="num">理想(推奨全部)</th><th class="num">理想損益</th></tr>
    {''.join(daily_rows)}
  </table>
  <p class="note">実際=実購入(メンテ・寝坊等で買えなかったレースを除く)。理想=システム推奨の全部。
  差の内訳は下の「取りこぼし」参照。</p>
</div>
{gap_html}
<p style="text-align:center;margin:16px 0">
  <a href="https://github.com/romancedawn59/boat-yosou/actions/workflows/grade.yml"
     style="display:inline-block;background:#1a7f37;color:#fff;font-weight:bold;
            padding:10px 22px;border-radius:20px;text-decoration:none;font-size:.9rem">
    ▶ 手動で採点を更新(GitHubが開きます)</a>
</p>
<p class="note">上のボタン→「Run workflow」→日付欄に採点したい日(YYYY-MM-DD、空なら今日)→緑のボタン。
1〜2分でこのページに反映されます。夜間の自動採点が日付をまたいで飛んだ日の復旧にも同じ手順を使えます。</p>
<p class="note">最終更新: {updated} / 毎晩23時台に自動更新。舟券の購入は自己責任で。</p>
<script>
const HITS = {hits_json};
const DAYS = {days_json};
const LABELS = {labels_json};
const yen = n => n.toLocaleString('ja-JP');
const signed = n => (n >= 0 ? '+' : '') + yen(n) + '円';
const card = document.getElementById('hits-card');
const titleEl = document.getElementById('hits-title');
const bodyEl = document.getElementById('hits-body');

// 第1階層: 予想者をタップ → 的中があった日付の一覧(その日の損益つき)
function showDays(key, scroll = true) {{
  document.querySelectorAll('tr.row').forEach(tr =>
    tr.classList.toggle('active', tr.dataset.key === key));
  const list = DAYS[key] || [];
  titleEl.textContent = LABELS[key] + ' の的中履歴';
  if (!list.length) {{
    bodyEl.innerHTML = '<p class="note">まだ当たったレースがありません。</p>';
  }} else {{
    const rows = list.map(d => {{
      const cls = d.pnl >= 0 ? 'pos' : 'neg';
      return '<tr class="day-row" data-key="' + key + '" data-date="' + d.date + '">'
        + '<td>' + d.date + '<span class="arrow">›</span></td>'
        + '<td class="num">' + d.n + 'レース的中</td>'
        + '<td class="num ' + cls + '">' + signed(d.pnl) + '</td></tr>';
    }}).join('');
    bodyEl.innerHTML = '<p class="note">日付をタップすると、その日の当たったレースが見られます。</p>'
      + '<table><tr><th>日付</th><th class="num">的中</th><th class="num">その日の損益</th></tr>'
      + rows + '</table>';
    bodyEl.querySelectorAll('tr.day-row').forEach(tr =>
      tr.addEventListener('click', () => showDayHits(tr.dataset.key, tr.dataset.date)));
  }}
  card.style.display = 'block';
  if (scroll) card.scrollIntoView({{behavior: 'smooth', block: 'nearest'}});
}}

// 第2階層: 日付をタップ → その日その予想者の当たったレース明細
function showDayHits(key, date) {{
  const list = (HITS[key] || []).filter(h => h.date === date);
  titleEl.textContent = LABELS[key] + '　' + date;
  const rows = list.map(h => {{
    const pnl = h.ret - h.stake;
    const cls = pnl >= 0 ? 'pos' : 'neg';
    // 自信ポイントがある日は「予想した配当 → 実際の配当」を並べて出す。
    // オッズを見ない設計なので、この対比が唯一の答え合わせになる
    const lines = h.lines.map(l => {{
      let s = l.label + ' <b>' + yen(l.payout) + '円</b>';
      if (l.conf) {{
        const gap = l.odds >= l.implied ? 'pos' : 'neg';
        s += '<br><span class="conf-cmp">自信' + (l.conf * 100).toFixed(1) + '%'
          + '（想定' + Math.round(l.implied).toLocaleString() + '倍）→ 実際'
          + '<span class="' + gap + '">' + l.odds.toLocaleString() + '倍</span></span>';
      }}
      return s;
    }}).join('<br>');
    return '<tr><td>' + h.venue + h.race_no + 'R</td><td>' + h.chaku + '</td>'
      + '<td class="hit-lines">' + lines + '</td>'
      + '<td class="num ' + cls + '">' + signed(pnl) + '</td></tr>';
  }}).join('');
  bodyEl.innerHTML = '<div class="back" data-key="' + key + '">‹ 日付一覧へ戻る</div>'
    + '<table><tr><th>レース</th><th>決着</th>'
    + '<th>的中した買い目（払戻）</th><th class="num">損益</th></tr>' + rows + '</table>';
  bodyEl.querySelector('.back').addEventListener('click', () => showDays(key));
  card.scrollIntoView({{behavior: 'smooth', block: 'nearest'}});
}}

document.querySelectorAll('tr.row').forEach(tr =>
  tr.addEventListener('click', () => showDays(tr.dataset.key)));
document.getElementById('hits-close').addEventListener('click', () => {{
  card.style.display = 'none';
  document.querySelectorAll('tr.row').forEach(tr => tr.classList.remove('active'));
}});

// 初期表示: 推奨運用の「ken 本命勝負所」を開いておく(スクロールはしない)
if ((DAYS['ken_hon'] || []).length) showDays('ken_hon', false);
</script>
</body>
</html>
"""


def main(d: date) -> None:
    picks_path = DATA_DIR / f"picks_{d.isoformat()}.json"
    if not picks_path.exists():
        print(f"{d}: picksファイルがありません({picks_path})。予想未実行の日はスキップ。")
        return

    conn = db.connect(DB_PATH)
    entry = grade_date(d.isoformat(), conn)
    conn.close()

    if entry is None:
        print(f"{d}: 結果がまだ確定していないため採点をスキップ。")
        return

    ledger = merge_entry(load_ledger(), entry)
    save_results(ledger)

    ken = entry["stats"]["ken_jissai"]
    print(f"{d}: 採点完了。実購入 {ken['races']}レース 損益{ken['ret'] - ken['stake']:+,}円。"
          f"通算 {len(ledger)}日分をstats.htmlへ出力。")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        target = date.fromisoformat(sys.argv[1])
    else:
        # 夜間採点cron(21:30/23:30)がGitHub遅延で0時を跨ぐと「今日」を採点して
        # 空振りする事故が多発した(7/10・7/13)。JST6時前の実行は前日を採点する
        from datetime import datetime, timedelta
        from config import JST
        now = datetime.now(JST)
        target = (now - timedelta(days=1)).date() if now.hour < 6 else now.date()
    main(target)
