import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "test"))

import db
from score_w2_wind_bias import load_declaration, score, verdict

DAY = "2027-01-01"


class TestScore(unittest.TestCase):
    def score(self, rows):
        """rows: (レース番号, 風速, 1着の艇番 or None, 単勝の払戻)"""
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.executescript(db.SCHEMA)
        for no, wind, winner, yen in rows:
            rid = db.make_race_id(DAY, 1, no)
            db.upsert_race(conn, {"race_id": rid, "date": DAY, "venue_code": 1, "race_no": no,
                                  "wind_speed_m": wind})
            if winner:
                db.upsert_payout(conn, {"race_id": rid, "bet_type": "単勝",
                                        "combination": winner, "amount_yen": yen})
        return score(conn, DAY, DAY, 5)

    def test_uses_previous_race_wind_and_skips_first_race(self):
        s = self.score([(1, 6, "1", 100), (2, 0, "3", 300), (3, 9, "1", 120)])
        self.assertEqual((s["strong_n"], s["weak_n"]), (1, 1))
        self.assertEqual((s["lane3"], s["lane1"], s["metric"]), (300, -120, 420))

    def test_missing_previous_race_or_payout_is_excluded(self):
        s = self.score([(1, 6, "1", 100), (2, 0, "3", 300), (3, 9, "1", 120),
                        (4, 1, None, 0), (6, 1, "1", 100)])
        self.assertEqual((s["strong_n"], s["weak_n"]), (1, 1))

    def test_no_races(self):
        self.assertIsNone(self.score([]))


class TestDeclaration(unittest.TestCase):
    def test_registered_values_are_fixed(self):
        """宣言後に条件を動かさないための固定"""
        d = load_declaration()
        self.assertLess(d["declared"], d["start"])
        self.assertEqual((d["start"], d["end"], d["extend"], d["purchase"]),
                         ("2027-01-01", "2027-06-30", False, False))
        self.assertEqual((d["strong_wind_m"], d["pass_over_pt"], d["reject_at_or_below_pt"],
                          d["min_strong_races"]), (5, 11, 0, 2500))

    def test_verdict_boundaries(self):
        d = load_declaration()
        cases = ((11.1, 2500, "合格"), (11, 2500, "判定できない"), (0.1, 2500, "判定できない"),
                 (0, 2500, "否定"), (50, 2499, "件数不足"))
        for metric, n, expected in cases:
            with self.subTest(metric=metric, n=n):
                self.assertEqual(verdict({"strong_n": n, "metric": metric}, d), expected)


if __name__ == "__main__":
    unittest.main()
