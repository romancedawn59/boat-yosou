"""事前宣言W2(強風時の市場の歪み)の採点CLI(読み取り専用・購入なし)

    py -X utf8 test/score_w2_wind_bias.py                        # 宣言した期間を採点
    py -X utf8 test/score_w2_wind_bias.py 2026-04-01 2026-12-19  # 期間を指定(照合用)

宣言は test/preregistered_market.jsonl。帯と買い目を持たない宣言なので、
track_preregistered.py が読む preregistered.jsonl には書かない(KeyErrorで止まる)。
"""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import DB_PATH

DECLARATIONS = Path(__file__).with_name("preregistered_market.jsonl")
NAME_PREFIX = "W2 "


def load_declaration() -> dict:
    rows = [json.loads(ln) for ln in DECLARATIONS.read_text(encoding="utf-8").splitlines() if ln]
    return next(r for r in rows if r["name"].startswith(NAME_PREFIX))


def score(conn: sqlite3.Connection, start: str, end: str, strong: int) -> dict[str, float] | None:
    """1つ前のレースの風で強風・弱風に分け、1号艇と3号艇の単勝回収率(%)の差を出す"""
    rows = conn.execute("""
        SELECT p.wind_speed_m >= ?, COUNT(*),
               SUM(COALESCE(t1.amount_yen, 0)), SUM(COALESCE(t3.amount_yen, 0))
        FROM races r
        JOIN races p ON p.race_id = substr(r.race_id, 1, 12) || printf('%02d', r.race_no - 1)
        LEFT JOIN payouts t1 ON t1.race_id = r.race_id
             AND t1.bet_type = '単勝' AND t1.combination = '1'
        LEFT JOIN payouts t3 ON t3.race_id = r.race_id
             AND t3.bet_type = '単勝' AND t3.combination = '3'
        WHERE r.date BETWEEN ? AND ? AND p.wind_speed_m IS NOT NULL
          AND EXISTS (SELECT 1 FROM payouts x WHERE x.race_id = r.race_id AND x.bet_type = '単勝')
        GROUP BY 1""", (strong, start, end)).fetchall()
    # 1口100円なので、払戻の平均がそのまま回収率(%)になる
    groups = {is_strong: (n, lane1 / n, lane3 / n) for is_strong, n, lane1, lane3 in rows}
    if 0 not in groups or 1 not in groups:
        return None
    (strong_n, strong1, strong3), (weak_n, weak1, weak3) = groups[1], groups[0]
    lane1, lane3 = strong1 - weak1, strong3 - weak3
    return {"strong_n": strong_n, "weak_n": weak_n, "lane1": lane1, "lane3": lane3,
            "metric": lane3 - lane1}


def verdict(result: dict[str, float], declaration: dict) -> str:
    if result["strong_n"] < declaration["min_strong_races"]:
        return "件数不足"
    if result["metric"] > declaration["pass_over_pt"]:
        return "合格"
    return "否定" if result["metric"] <= declaration["reject_at_or_below_pt"] else "判定できない"


def main() -> None:
    declaration = load_declaration()
    start, end = sys.argv[1:3] if len(sys.argv) == 3 else (declaration["start"], declaration["end"])
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    result = score(conn, start, end, declaration["strong_wind_m"])
    conn.close()
    if result is None:
        print(f"{start} 〜 {end}: 対象レースがありません")
        return
    print(f"{start} 〜 {end}: {({k: round(v, 1) for k, v in result.items()})} {verdict(result, declaration)}")


if __name__ == "__main__":
    main()
