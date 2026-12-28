"""Synthetic regressions. No network, models, or personal slots."""

import tempfile
from datetime import datetime
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tsumugi_store import TsumugiL5Store
from tsumugi_dialogue import dates
from tsumugi_recall import JST


class Changes(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.st = TsumugiL5Store("test", "test", pdir=self.path)
        self.arr = np.ones((3, 3840), dtype=np.float16)
        self.prov = dict(spoken_at="2026-12-28T23:59:00+09:00", conversation="hash")
        self.day = "2026-12-28"
        (self.mid,) = self.st.revise("one", {}, [self.item("first")], self.prov)

    def item(self, key, **kw):
        return dict(
            dict(
                arr=self.arr, digest=self.st.make_hash(key), kind="goal", tag="goal", day=self.day, status="active"
            ),
            **kw,
        )

    def retire(self, state):
        return {self.mid: ("active", state, self.day)}

    def reopen(self):
        self.st = TsumugiL5Store("test", "test", pdir=self.path)
        return self.st.list_memories(visible=True)

    def test_jst(self):
        when = datetime(2026, 12, 28, 23, 59, tzinfo=JST)
        self.assertEqual(dates("今日の予定を明日に", when), [self.day, "2026-12-29"])
        self.assertEqual(dates("土曜日", when), ["2027-01-02"])
        self.assertFalse(dates("この前", when))

    def test_promote_forget_replay(self):
        st = self.st
        (draft,) = st.revise("two", {}, [self.item("idea", status="candidate", related=self.mid)], self.prov)
        self.assertEqual([m["id"] for m, _ in st.get_active_items()], [self.mid])
        changes = self.retire("previous")
        changes[draft] = ("candidate", "discarded", self.day)
        new = self.item("new", parent=self.mid)
        (final,) = st.revise("three", changes, [new], self.prov)
        self.assertIsNone(st.revise("three", changes, [new], self.prov))
        self.assertIsNone(st.load_array(draft))
        self.assertEqual(["active", "previous"], [m["status"] for m in self.reopen()])
        self.assertEqual([m["id"] for m, _ in self.st.get_active_items()], [final])
        self.st.hard_delete_lineage(final, "four")
        self.assertFalse(self.reopen())
        self.assertFalse(list(self.st.tensor_dir.glob("*.npy")))
        self.assertIsNone(self.st.revise("one", {}, [self.item("first")], self.prov))

    def test_all_or_nothing(self):
        with patch.object(self.st, "_save_arr_atomic", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.st.revise("two", self.retire("previous"), [self.item("new")], self.prov)
        self.assertFalse(self.st.has_turn_committed("two"))
        self.assertEqual(self.reopen()[0]["status"], "active")
        self.st.revise("two", self.retire("cancelled"), [], self.prov)
        with self.assertRaises(ValueError):
            self.st.revise("three", self.retire("previous"), [self.item("new")], self.prov)
        self.assertEqual(self.reopen()[0]["status"], "cancelled")
        self.assertFalse(self.st.get_active_items())

    def test_error_is_not_history(self):
        later = dict(self.prov, spoken_at="2026-12-29T00:01:00+09:00")
        self.st.revise("two", self.retire("corrected"), [self.item("new", parent=self.mid)], later)
        self.assertIsNone(self.st.load_array(self.mid))
        (fixed,) = self.reopen()
        self.assertEqual(fixed["spoken_at"], self.prov["spoken_at"])
        self.assertEqual(fixed["edited_at"], later["spoken_at"])
        self.assertEqual(fixed["plan_day"], self.day)
        self.assertIsNone(self.st.load_array(self.mid))


if __name__ == "__main__":
    unittest.main()
