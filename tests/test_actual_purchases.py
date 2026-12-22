"""実際の購入(記録がある分だけを購入とみなす)の採点テスト"""
import json
import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "test"))

import db
import grade_predictions as G
import rebuild_actual as R
from config import PURCHASE_RECORD_SINCE, VENUE_NAMES
from tax_summary import collect_hits as tax_hits

DOCS = ROOT / "docs" / "data"
AFTER = "2026-10-01"
BEFORE = "2026-08-10"
KEN = [["3連複", "1=2=3", 200, "本線"], ["3連単", "2-1-3", 100, "差され"]]


def _race(day: str, race_no: int, shobusho) -> dict:
    return {"race_id": db.make_race_id(day, 4, race_no), "venue_code": 4, "race_no": race_no,
            "shobusho": shobusho, "a": [], "b": [], "c": [], "ken": KEN}


def _conn(day: str, race_nos=(1, 2)) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(db.SCHEMA)
    for no in race_nos:
        rid = db.make_race_id(day, 4, no)
        db.upsert_race(conn, {"race_id": rid, "date": day, "venue_code": 4, "race_no": no})
        for bt, comb, yen in (("3連複", "1=2=3", 500), ("3連単", "1-2-3", 1500)):
            db.upsert_payout(conn, {"race_id": rid, "bet_type": bt,
                                    "combination": comb, "amount_yen": yen})
    return conn


def _records(purchases=(), extras=(), gaps=()):
    return (patch.object(G, "load_purchases", return_value=list(purchases)),
            patch.object(G, "load_extra_purchases", return_value=list(extras)),
            patch.object(G, "load_purchase_gaps", return_value=list(gaps)))


class ActualCase(unittest.TestCase):
    def grade(self, picks, conn, **records):
        p, e, g = _records(**records)
        with p, e, g:
            day, gaps = G.grade_day(picks, conn)
            hits = G.collect_hits(picks, conn, picks["date"])
        return day, gaps, hits


class TestRecordedPurchasesOnly(ActualCase):
    def test_no_record_means_not_bought(self):
        picks = {"date": AFTER, "races": [_race(AFTER, 1, "本命"), _race(AFTER, 2, "超混戦")]}
        day, gaps, hits = self.grade(picks, _conn(AFTER))
        self.assertEqual(day["ken_hon"]["races"], 1)      # 理想は不変
        self.assertEqual(day["ken_konsen"]["races"], 1)
        self.assertEqual(day["ken_jissai"], G._zero())
        self.assertEqual({g["reason"] for g in gaps}, {G.NO_RECORD_REASON})
        self.assertEqual(hits["ken_jissai"], [])
        self.assertEqual(len(hits["ken_hon"]), 1)

    def test_recorded_race_is_bought_and_graded_by_plan(self):
        picks = {"date": AFTER, "races": [_race(AFTER, 1, "本命"), _race(AFTER, 2, "本命")]}
        rec = [{"date": AFTER, "venue": "平和島", "race_no": 2}]
        day, gaps, hits = self.grade(picks, _conn(AFTER), purchases=rec)
        self.assertEqual(day["ken_jissai"], {"stake": 300, "ret": 1000, "races": 1, "hits": 1})
        self.assertEqual(day["ken_extra"]["races"], 0)
        self.assertEqual([g["race_no"] for g in gaps], [1])
        self.assertEqual([h["race_no"] for h in hits["ken_jissai"]], [2])

    def test_recorded_attention_race_counts_as_extra_too(self):
        picks = {"date": AFTER, "races": [_race(AFTER, 1, "要注目"), _race(AFTER, 2, None)]}
        rec = [{"date": AFTER, "venue": "平和島", "race_no": n} for n in (1, 2)]
        day, gaps, hits = self.grade(picks, _conn(AFTER), purchases=rec)
        for key in ("ken_jissai", "ken_extra"):
            self.assertEqual(day[key]["races"], 2)
            self.assertEqual(day[key]["ret"], 2000)
            self.assertEqual(len(hits[key]), 2)
        self.assertEqual(day["ken_jun"]["races"], 1)
        self.assertEqual(gaps, [])

    def test_known_gap_reason_is_kept(self):
        picks = {"date": AFTER, "races": [_race(AFTER, 1, "本命")]}
        gap = [{"date": AFTER, "venue": "平和島", "race_no": 1, "reason": "寝坊"}]
        _day, gaps, _hits = self.grade(picks, _conn(AFTER), gaps=gap)
        self.assertEqual(gaps[0]["reason"], "寝坊")

    def test_default_bought_before_switch_date(self):
        self.assertLess(BEFORE, PURCHASE_RECORD_SINCE)
        picks = {"date": BEFORE, "races": [_race(BEFORE, 1, "本命")]}
        day, gaps, _hits = self.grade(picks, _conn(BEFORE))
        self.assertEqual(day["ken_jissai"]["races"], 1)
        self.assertEqual(gaps, [])


class TestExtraHits(ActualCase):
    def _extra(self, **kw):
        return {"date": AFTER, "venue": "平和島", "race_no": 1, "stake": 1400, "ret": 1000, **kw}

    def _tax_rows(self, extra):
        picks = {"date": AFTER, "races": []}
        day, _gaps, hits = self.grade(picks, _conn(AFTER), extras=[extra])
        return tax_hits([{"date": AFTER, "stats": day, "hits": hits}], "JISSAI")

    def test_extra_win_reaches_tax_summary_with_winning_stake(self):
        rows = self._tax_rows(self._extra(lines=[{"label": "3連複 1=2=3（200円）", "payout": 1000}]))
        self.assertEqual([(r["line_stake"], r["line_payout"], r["chaku"]) for r in rows],
                         [(200, 1000, "1-2-3")])

    def test_extra_win_without_lines_is_not_dropped(self):
        rows = self._tax_rows(self._extra())
        self.assertEqual([(r["line_stake"], r["line_payout"]) for r in rows], [(0, 1000)])

    def test_losing_extra_with_unknown_race_makes_no_hit(self):
        self.assertEqual(self._tax_rows(self._extra(race_no=None, ret=0)), [])


class TestRebuildActual(unittest.TestCase):
    def test_only_actual_fields_change(self):
        picks = {"date": AFTER, "races": [_race(AFTER, 1, "本命"), _race(AFTER, 2, "本命")]}
        ideal = {"stake": 999, "ret": 888, "races": 7, "hits": 6}
        entry = {"date": AFTER,
                 "stats": {"a": ideal, "ken_hon": ideal, "ken_jissai": ideal, "ken_extra": ideal},
                 "hits": {"ken_hon": ["元のまま"], "ken_jissai": ["古い"]}, "gaps": []}
        legacy = {"date": "2026-07-10", "stats": {"ken_hon": ideal}, "hits": {}}
        rec = [{"date": AFTER, "venue": "平和島", "race_no": 2}]
        p, e, g = _records(purchases=rec)
        with p, e, g:
            out = R.rebuild([legacy, entry], lambda _d: picks, _conn(AFTER))
        self.assertEqual(out[0], legacy)                       # 実際欄が無い旧日は触らない
        self.assertEqual(out[1]["stats"]["ken_hon"], ideal)
        self.assertEqual(out[1]["stats"]["a"], ideal)
        self.assertEqual(out[1]["hits"]["ken_hon"], ["元のまま"])
        self.assertEqual(out[1]["stats"]["ken_jissai"]["races"], 1)
        self.assertEqual(out[1]["stats"]["ken_extra"]["races"], 0)
        self.assertEqual(len(out[1]["hits"]["ken_jissai"]), 1)
        self.assertEqual(len(out[1]["gaps"]), 1)

    def test_day_without_results_becomes_zero(self):
        entry = {"date": AFTER, "stats": {"ken_jissai": {"stake": 1, "ret": 1, "races": 1, "hits": 1}},
                 "hits": {}, "gaps": []}
        p, e, g = _records()
        with p, e, g:
            out = R.rebuild([entry], lambda _d: {"date": AFTER, "races": []}, _conn(AFTER, ()))
        self.assertEqual(out[0]["stats"]["ken_jissai"], G._zero())


class TestRecordFiles(unittest.TestCase):
    """記録ファイルの書き間違いは黙って集計から消えるため、実データを検査する"""

    def test_every_purchase_matches_a_published_plan(self):
        rows = json.loads((DOCS / "purchases.json").read_text(encoding="utf-8"))
        keys = [(r["date"], r["venue"], r["race_no"]) for r in rows]
        self.assertEqual(len(keys), len(set(keys)))
        for day, venue, no in keys:
            with self.subTest(day=day, venue=venue, race_no=no):
                self.assertGreaterEqual(day, PURCHASE_RECORD_SINCE)
                picks = json.loads((DOCS / f"picks_{day}.json").read_text(encoding="utf-8"))
                self.assertTrue([r for r in picks["races"] if r["race_no"] == no
                                 and VENUE_NAMES[r["venue_code"]] == venue and r["ken"]])

    def test_extra_winning_lines_add_up(self):
        for e in json.loads((DOCS / "extra_purchases.json").read_text(encoding="utf-8")):
            with self.subTest(day=e["date"], venue=e["venue"]):
                self.assertEqual(sum(ln["payout"] for ln in e.get("lines", [])), e["ret"])


if __name__ == "__main__":
    unittest.main()
