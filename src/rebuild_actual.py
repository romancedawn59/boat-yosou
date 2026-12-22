"""過去の「実際」欄だけを、購入記録に合わせて作り直すCLI

    python rebuild_actual.py [--db boat.dbのパス]

購入記録(purchases / extra_purchases / purchase_gaps)を後から直したときに使う。
reports/site/data のledger.jsonを読み、実際・推奨外・取りこぼしだけを置き換えて
stats.htmlも作り直す。理想の成績とA/B/Cには触れない。DBは読み取り専用で開く。
"""
import argparse
import json
import sqlite3
from pathlib import Path
from typing import Callable

import grade_predictions as G
from config import DB_PATH

ACTUAL_KEYS = ("ken_jissai", "ken_extra")


def rebuild(ledger: list[dict], load_picks: Callable[[str], dict],
            conn: sqlite3.Connection) -> list[dict]:
    """ken_jissaiを持つ日だけ実際側を計算し直した新しいledgerを返す"""
    out = []
    for entry in ledger:
        if "ken_jissai" not in entry["stats"]:
            out.append(entry)  # 理想と実際を分ける前の日(2026-07-18以前)
            continue
        picks = load_picks(entry["date"])
        day, gaps = G.grade_day(picks, conn)
        hits = G.collect_hits(picks, conn, entry["date"])
        out.append({
            **entry,
            "stats": {**entry["stats"],
                      **{k: day[k] if day else G._zero() for k in ACTUAL_KEYS}},
            "hits": {**entry.get("hits", {}), **{k: hits[k] for k in ACTUAL_KEYS}},
            "gaps": gaps,
        })
    return out


def load_picks(day: str) -> dict:
    return json.loads((G.DATA_DIR / f"picks_{day}.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    conn = sqlite3.connect(f"file:{args.db.as_posix()}?mode=ro", uri=True)
    ledger = rebuild(G.load_ledger(), load_picks, conn)
    conn.close()
    G.save_ledger(ledger)
    (G.SITE_DIR / "stats.html").write_text(G.render_stats(ledger), encoding="utf-8")
    print(f"{len(ledger)}日分の実際欄を作り直しました。")


if __name__ == "__main__":
    main()
