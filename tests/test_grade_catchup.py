"""採点もれの日をさかのぼって採点し直す仕組みのテスト"""
import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import db
import grade_catchup as C
import grade_predictions as G
from config import JST


def _entry(day: str, races: int) -> dict:
    return {"date": day, "stats": {"a": {"stake": 100 * races, "ret": 0, "races": races, "hits": 0}},
            "hits": {}, "gaps": []}


def _at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=JST)


class TestPendingDates(unittest.TestCase):
    COUNTS = {"2026-12-01": 12, "2026-12-19": 12, "2026-12-20": 12, "2026-12-21": 12, "2026-12-22": 12}

    def pending(self, ledger, now, days=14):
        return C.pending_dates(ledger, self.COUNTS, _at(now), days)

    def test_delayed_morning_run_picks_up_previous_day(self):
        """12/21夜の採点が翌朝7時にずれても12/21を採点する(実際に起きた空振り)"""
        ledger = [_entry("2026-12-19", 12), _entry("2026-12-20", 12)]
        self.assertEqual(self.pending(ledger, "2026-12-22 07:10"), ["2026-12-21"])

    def test_partial_day_is_graded_again(self):
        ledger = [_entry("2026-12-19", 12), _entry("2026-12-20", 5), _entry("2026-12-21", 12)]
        self.assertEqual(self.pending(ledger, "2026-12-22 07:10"), ["2026-12-20"])

    def test_today_is_graded_only_at_night(self):
        ledger = [_entry(d, 12) for d in ("2026-12-19", "2026-12-20", "2026-12-21")]
        self.assertEqual(self.pending(ledger, "2026-12-22 13:00"), [])
        self.assertEqual(self.pending(ledger, "2026-12-22 21:30"), ["2026-12-22"])

    def test_old_days_are_left_unless_window_is_widened(self):
        ledger = [_entry(d, 12) for d in ("2026-12-19", "2026-12-20", "2026-12-21")]
        self.assertEqual(self.pending(ledger, "2026-12-22 07:10", days=30), ["2026-12-01"])


class TestMergeEntry(unittest.TestCase):
    def test_adds_and_replaces_in_date_order(self):
        ledger = G.merge_entry([_entry("2026-12-20", 5)], _entry("2026-12-19", 12))
        ledger = G.merge_entry(ledger, _entry("2026-12-20", 12))
        self.assertEqual([(e["date"], e["stats"]["a"]["races"]) for e in ledger],
                         [("2026-12-19", 12), ("2026-12-20", 12)])

    def test_never_loses_races_already_graded(self):
        """手元のDBに結果が欠けていても、採点済みのレースを減らさない"""
        ledger = [_entry("2026-12-20", 12)]
        self.assertEqual(G.merge_entry(ledger, _entry("2026-12-20", 4)), ledger)


class TestCatchup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.conn.executescript(db.SCHEMA)
        data_dir = patch.object(G, "DATA_DIR", self.data)
        data_dir.start()
        self.addCleanup(data_dir.stop)
        for day in ("2026-12-20", "2026-12-21"):
            race = {"race_id": db.make_race_id(day, 4, 1), "venue_code": 4, "race_no": 1,
                    "shobusho": None, "a": [["2連複", "1=2", 0.3]], "b": [], "c": [], "ken": []}
            (self.data / f"picks_{day}.json").write_text(
                json.dumps({"date": day, "races": [race]}), encoding="utf-8")

    def _collect(self, conn, d, force):
        self.assertTrue(force)  # 途中までの結果を取り直すため
        if d.isoformat() == "2026-12-20":
            raise ConnectionError("取得失敗")
        rid = db.make_race_id(d.isoformat(), 4, 1)
        db.upsert_race(conn, {"race_id": rid, "date": d.isoformat(), "venue_code": 4, "race_no": 1})
        db.upsert_payout(conn, {"race_id": rid, "bet_type": "2連複", "combination": "1=2",
                                "amount_yen": 500})
        return True, True

    def test_collects_and_grades_even_if_another_day_fails(self):
        with patch.object(C, "collect_day", side_effect=self._collect):
            ledger = C.catch_up([], ["2026-12-20", "2026-12-21"], self.conn)
        self.assertEqual([e["date"] for e in ledger], ["2026-12-21"])
        self.assertEqual(ledger[0]["stats"]["a"]["ret"], 500)

    def test_ungraded_days_are_shown_on_stats_page(self):
        ledger = [_entry("2026-12-21", 1)]
        missing = G.ungraded_dates(ledger, "2026-12-22")
        self.assertEqual(missing, ["2026-12-20"])
        self.assertIn("採点できていない日: 2026-12-20", G.render_stats(ledger, missing))
        self.assertNotIn("採点できていない日", G.render_stats(ledger))

    def test_today_is_not_reported_as_ungraded(self):
        self.assertEqual(G.ungraded_dates([], "2026-12-21"), ["2026-12-20"])


if __name__ == "__main__":
    unittest.main()
