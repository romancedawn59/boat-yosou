"""配信時刻と締切を比べて、配信前に締切が過ぎていたレースを見分ける

朝の配信が昼や夕方まで遅れた日は、締切を過ぎたレースの予想も一緒に配信される。
買えないレースなので、紙上成績と事前宣言の採点から外す(2026-12-23)。

配信時刻と締切はpicks JSONに書かれている(2026-12-23〜)。それより前の日の配信時刻は
gitのコミット時刻から復元し、docs/data/publish_times.json に置いた。締切はDBから補う
(DBの締切が空の2日だけ、公式の出走表から取った値を同じファイルに置いた)。
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Mapping

from config import JST

FILE_NAME = "publish_times.json"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"  # races.deadline_timeと同じ形(文字列のまま比べられる)


def now_text() -> str:
    return datetime.now(JST).strftime(TIME_FORMAT)


def load_publish_times(data_dir: Path) -> dict[str, dict]:
    """{日付: {"published_at": 配信時刻, "deadlines": {race_id: 締切}}}(deadlinesは2日分だけ)"""
    path = data_dir / FILE_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def mark_late(picks: dict, db_deadlines: Mapping[str, str | None],
              publish_times: Mapping[str, dict]) -> str:
    """各レースに _deadline(締切)と _late(配信前に締切が過ぎていたか)を付け、配信時刻を返す

    配信時刻か締切が分からないレースは、外す根拠が無いので _late=False にする。
    """
    past = publish_times.get(picks["date"], {})
    published = picks.get("published_at") or past.get("published_at", "")
    for race in picks["races"]:
        rid = race["race_id"]
        deadline = (race.get("deadline") or past.get("deadlines", {}).get(rid)
                    or db_deadlines.get(rid) or "")
        race["_deadline"] = deadline
        race["_late"] = bool(published and deadline and deadline <= published)
    return published
