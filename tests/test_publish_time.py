"""配信前に締切が過ぎていたレースを成績から外す仕組みのテスト"""
import json
import re
import sqlite3
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import db
import grade_catchup as C
import grade_predictions as G
import predict
from config import PURCHASE_RECORD_SINCE
from publish_time import FILE_NAME, load_publish_times, mark_late

DOCS = ROOT / "docs" / "data"
DAY = "2026-12-11"
KEN = [["3連複", "1=2=3", 200, "本線"], ["3連単", "2-1-3", 100, "差され"]]
STAMP = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"


def _picks(published: str | None = f"{DAY} 12:00:00", shobusho: str = "本命") -> dict:
    """1Rは11:59締切、2Rは12:01締切"""
    races = [{"race_id": db.make_race_id(DAY, 4, no), "venue_code": 4, "race_no": no,
              "deadline": f"{DAY} {hm}:00", "shobusho": shobusho,
              "a": [["2連複", "1=2", 0.3]], "b": [], "c": [], "ken": KEN}
             for no, hm in ((1, "11:59"), (2, "12:01"))]
    return {"date": DAY, "races": races} | ({"published_at": published} if published else {})


class TestMarkLate(unittest.TestCase):
    def late(self, picks, db_deadlines=None, times=None):
        mark_late(picks, db_deadlines or {}, times or {})
        return [r["_late"] for r in picks["races"]]

    def test_deadline_at_or_before_publish_is_late(self):
        self.assertEqual(self.late(_picks()), [True, False])
        self.assertEqual(self.late(_picks(f"{DAY} 12:01:00")), [True, True])

    def test_past_days_use_backfilled_time_and_db_deadline(self):
        picks = _picks(published=None)
        ids = [r["race_id"] for r in picks["races"]]
        for r in picks["races"]:
            del r["deadline"]
        times = {DAY: {"published_at": f"{DAY} 12:00:00", "deadlines": {ids[0]: f"{DAY} 11:00:00"}}}
        self.assertEqual(self.late(picks, {ids[0]: None, ids[1]: f"{DAY} 11:30:00"}, times),
                         [True, True])

    def test_unknown_time_or_deadline_is_not_excluded(self):
        self.assertEqual(self.late(_picks(published=None)), [False, False])
        picks = _picks()
        picks["races"][0]["deadline"] = None
        self.assertEqual(self.late(picks), [False, False])


class TestGrading(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.conn.executescript(db.SCHEMA)
        for no in (1, 2):
            rid = db.make_race_id(DAY, 4, no)
            db.upsert_race(self.conn, {"race_id": rid, "date": DAY, "venue_code": 4, "race_no": no})
            for bt, comb, yen in (("3連複", "1=2=3", 500), ("2連複", "1=2", 300)):
                db.upsert_payout(self.conn, {"race_id": rid, "bet_type": bt,
                                             "combination": comb, "amount_yen": yen})

    def grade(self, picks, purchases=()):
        with patch.object(G, "load_purchases", return_value=list(purchases)), \
                patch.object(G, "load_extra_purchases", return_value=[]), \
                patch.object(G, "load_purchase_gaps", return_value=[]):
            day, gaps = G.grade_day(picks, self.conn)
            return {"date": DAY, "stats": day, "gaps": gaps,
                    "hits": G.collect_hits(picks, self.conn, DAY),
                    "late": G.late_summary(picks, self.conn)}

    def test_late_race_is_left_out_of_ideal_and_recorded(self):
        e = self.grade(_picks())
        for key in ("a", "ken", "ken_hon"):
            with self.subTest(key=key):
                self.assertEqual(e["stats"][key]["races"], 1)
                self.assertEqual([h["race_no"] for h in e["hits"][key]], [2])
        self.assertEqual([g["race_no"] for g in e["gaps"]], [2])
        self.assertEqual(e["late"], {
            "published_at": f"{DAY} 12:00:00", "races": 1,
            "recommended": [{"venue": "平和島", "race_no": 1, "shobusho": "本命",
                             "stake": 300, "ret": 1000}]})

    def test_recorded_purchase_stays_in_actual(self):
        """実際側は購入の記録が正本。配信時刻では消さない"""
        self.assertGreaterEqual(DAY, PURCHASE_RECORD_SINCE)
        e = self.grade(_picks(), [{"date": DAY, "venue": "平和島", "race_no": 1}])
        self.assertEqual(e["stats"]["ken_jissai"], {"stake": 300, "ret": 1000, "races": 1, "hits": 1})
        self.assertEqual([h["race_no"] for h in e["hits"]["ken_jissai"]], [1])
        self.assertEqual(e["stats"]["ken_hon"]["races"], 1)

    def test_excluded_races_still_count_as_graded(self):
        """外した分を未採点と数えると、毎晩同じ日を採点し直してしまう"""
        for published, late in ((f"{DAY} 12:00:00", 1), (f"{DAY} 18:00:00", 2)):
            with self.subTest(late=late):
                e = self.grade(_picks(published))
                self.assertEqual((e["late"]["races"], G.graded_races(e)), (late, 2))
                self.assertEqual(C.pending_dates([e], {DAY: 2}, C.datetime(2026, 12, 12, 7), 14), [])

    def test_stats_page_shows_excluded_count(self):
        self.assertIn("配信前に締切が過ぎていた1レース(うち本命・超混戦1レース)",
                      G.render_stats([self.grade(_picks())]))
        self.assertNotIn("配信前に締切が過ぎていた",
                         G.render_stats([self.grade(_picks(f"{DAY} 08:00:00"))]))


class TestPicksJson(unittest.TestCase):
    def test_has_publish_time_and_deadline(self):
        race = {"race_id": "x", "venue_code": 4, "race_no": 1, "deadline": f"{DAY} 11:59:00",
                "ranked": [], "picks_a": [], "picks_b": [], "picks_c": [],
                "bets": {"confidence": "波乱", "plan": []}}
        out = predict._picks_json(date.fromisoformat(DAY), [race])
        self.assertRegex(out["published_at"], f"^{STAMP}$")
        self.assertEqual(out["races"][0]["deadline"], f"{DAY} 11:59:00")


class TestBackfillFile(unittest.TestCase):
    """配信時刻が抜けた日は黙って全レースが成績に入るため、実データを検査する"""

    def test_every_published_day_has_a_time(self):
        times = load_publish_times(DOCS)
        self.assertTrue((DOCS / FILE_NAME).exists())
        for path in DOCS.glob("picks_*.json"):
            day = path.stem.removeprefix("picks_")
            picks = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(day=day):
                stamp = picks.get("published_at") or times.get(day, {}).get("published_at", "")
                self.assertTrue(re.fullmatch(STAMP, stamp))

    def test_backfilled_deadlines_belong_to_the_day(self):
        for day, t in load_publish_times(DOCS).items():
            for rid, deadline in t.get("deadlines", {}).items():
                with self.subTest(race_id=rid):
                    self.assertTrue(rid.startswith(day.replace("-", "")))
                    self.assertTrue(re.fullmatch(STAMP, deadline) and deadline.startswith(day))


if __name__ == "__main__":
    unittest.main()
