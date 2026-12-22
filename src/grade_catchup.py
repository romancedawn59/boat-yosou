"""採点もれの日をさかのぼって、結果の取り直しと採点を行うCLI(夜間採点の本体)

    python grade_catchup.py              # 直近14日の採点もれ・一部だけの採点をやり直す
    python grade_catchup.py --days 200   # さかのぼる日数を変える
    python grade_catchup.py 2026-12-21   # 日付を指定する

GitHubの定期実行は6〜20時間遅れることがあり、「起動した日」を採点する方式では
予想の無い翌日を見に行って空振りし、前日分が二度と採点されなかった(2026-12-20調査)。
そのため起動時刻に頼らず、予想があるのに採点が済んでいない日を探して採点する。
"""
import argparse
import json
from datetime import date, datetime, timedelta

import db
import grade_predictions as G
from collect import collect_day
from config import DB_PATH, JST

CATCHUP_DAYS = 14   # 中止レースのある日は埋まり切らないため、さかのぼる日数を区切る
TODAY_FROM_HOUR = 21  # 当日分は最終レースが終わるこの時刻以降だけ採点する


def pending_dates(ledger: list[dict], pick_counts: dict[str, int], now: datetime,
                  days: int) -> list[str]:
    """予想があるのに未採点、または一部のレースしか採点していない日を古い順に返す"""
    graded = {e["date"]: G.graded_races(e) for e in ledger}
    first = (now.date() - timedelta(days=days)).isoformat()
    last_day = now.date() if now.hour >= TODAY_FROM_HOUR else now.date() - timedelta(days=1)
    return sorted(d for d, count in pick_counts.items()
                  if first <= d <= last_day.isoformat() and graded.get(d, 0) < count)


def load_pick_counts() -> dict[str, int]:
    """{日付: 予想したレース数}"""
    return {p.stem.removeprefix("picks_"): len(json.loads(p.read_text(encoding="utf-8"))["races"])
            for p in G.DATA_DIR.glob("picks_*.json")}


def catch_up(ledger: list[dict], days: list[str], conn) -> list[dict]:
    """各日の結果を取り直して採点したledgerを返す。取得に失敗した日は手元の結果で採点する"""
    for d in days:
        try:
            collect_day(conn, date.fromisoformat(d), force=True)
        except Exception as e:
            conn.rollback()
            print(f"::warning::{d}: 結果を取り直せませんでした({e})")
        entry = G.grade_date(d, conn)
        if entry is None:
            print(f"::warning::{d}: 結果が無いため採点できません")
            continue
        ledger = G.merge_entry(ledger, entry)
        print(f"{d}: {G.graded_races(entry)}レースを採点")
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", nargs="?", help="採点する日付(YYYY-MM-DD)")
    parser.add_argument("--days", type=int, default=CATCHUP_DAYS)
    args = parser.parse_args()

    ledger = G.load_ledger()
    days = [args.target] if args.target else pending_dates(
        ledger, load_pick_counts(), datetime.now(JST), args.days)
    if not days:
        print("採点もれはありません。")
        return
    conn = db.connect(DB_PATH)
    updated = catch_up(ledger, days, conn)
    conn.close()
    if updated != ledger:
        G.save_results(updated)


if __name__ == "__main__":
    main()
