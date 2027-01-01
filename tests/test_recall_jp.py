"""Offline tests using only synthetic utterances and temporary stores."""
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tsumugi_recall as jp
import tsumugi_spans as spans
from tsumugi_coord import TsumugiCoordinator, TsumugiL5Store

NOON = datetime(2026, 12, 28, 12, 7, tzinfo=jp.JST)
NIGHT = "2026-12-27T18:27:00+00:00"
PREV = "2026-12-27T23:56:00+0900"


class Dates(unittest.TestCase):
    def test_japan(self):
        cue = jp.Cue("昨日の相談の続きなんだけどさ", NOON)
        self.assertFalse(cue.strict)
        scores = [cue.weight(dict(spoken_at=t)) for t in (
            PREV, NIGHT, "2026-12-28T04:59:00+09:00", "2026-12-28T05:01:00+09:00",
            "2026-12-28T11:20:00+09:00")]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreater(scores[3], scores[4])
        self.assertEqual(jp.instant(NIGHT).hour, 3)
        self.assertIsNone(jp.instant("2026-12-27T18:27:00"))
        self.assertGreater(jp.Cue("さっきの話", NOON.replace(hour=0)).weight(dict(spoken_at=PREV)), 3)

    def test_strict_and_legacy(self):
        for query in ("昨日だけ", "12月27日に話した分だけ", "１２月２７日の相談覚えてる？"):
            cue = jp.Cue(query, NOON)
            self.assertTrue(jp.requested(query))
            self.assertIsNone(cue.weight(dict(spoken_at=NIGHT)))
            self.assertIsNone(cue.weight(dict(created_at=PREV)))
            self.assertEqual(cue.weight(dict(spoken_at=PREV)), 4)
        self.assertIn("不明", jp.Cue("何時に話したっけ？", NOON).guidance([({"created_at": PREV}, None)]))
        self.assertIsNone(jp.Cue("昨日行った旅行覚えてる？", NOON).day)
        self.assertEqual(jp.Cue("昨日相談した旅行覚えてる？", NOON).day.day, 27)

    def test_short_queries(self):
        for q, focus in [("昨日した旅行相談覚えてる？", "旅行"), ("前に、友達のことで相談したの覚えてる？", "友達"),
                         ("昨日の撮影の件覚えてる？", "撮影"), ("最近の買い物の話覚えてる？", "買い物"),
                         ("昨日の相談の続きなんだけどさ", ""), ("あれからさ", "")]:
            self.assertTrue(jp.requested(q))
            self.assertEqual(jp.Cue(q, NOON).topic, focus)
        self.assertFalse(jp.requested("富士山の標高は？"))

    def test_seen_vs_if(self):
        for text, keep in [("家で楽器を録音したら雑音が入った", True), ("もし録音したらどうしよう", False),
                           ("明日が休日だったら", False)]:
            act = spans.select(text, spans.ranges(text), {"items": [{"index": 0, "kind": "episode"}]})
            self.assertEqual(bool(act), keep)


class StoreAndRetrieval(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = TsumugiL5Store("synthetic", "test", pdir=Path(temp.name))
        self.arr = np.ones((2, 3840), np.float16)

    def test_correct_delete(self):
        st = self.store
        mid, _ = st.add_memory(self.arr, "episode", "episode", "1", spoken_at=NIGHT, conversation="opaque")
        st.load_array(mid)
        new, _ = st.add_memory(self.arr, "episode", "episode", "2", supersedes_id=mid)
        st.invalidate_tensor(mid)
        reopened = TsumugiL5Store("synthetic", "test", pdir=st.pdir)
        row, = reopened.list_memories()
        self.assertEqual((new, NIGHT, "opaque"), (row["id"], row["spoken_at"], row["conversation"]))
        self.assertIsNone(reopened.load_array(mid))
        reopened.hard_delete_lineage(new)
        self.assertFalse(reopened.get_active_items())
        with reopened._conn() as conn:
            self.assertEqual(0, conn.execute("SELECT count(*) FROM utterances").fetchone()[0])

    async def test_gates_and_choice(self):
        c = object.__new__(TsumugiCoordinator)
        c.slots = SimpleNamespace(active_store=self.store)
        c.llama_encode_l5 = AsyncMock(return_value=(self.arr, None, None))
        c.llama_chat_once = AsyncMock(return_value="はい")
        c.gates = SimpleNamespace(tau=.9, topk_candidates=lambda q, a, k_max, **kw: list(range(len(a))))
        for i, t in enumerate([NIGHT, PREV, "2026-12-28T11:00:00+09:00"]):
            self.store.add_memory(self.arr, "episode", "episode", str(i), spoken_at=t)
        async def recall(q, ids=()):
            result = await c.recall_for_turn(q, now=NOON, previous=ids)
            return [m["utterance_hash"] for m, _ in result["recalled_items"]]
        self.assertFalse(await recall("一般的な質問"))
        self.assertEqual(await recall("昨日の相談覚えてる？"), ["1", "0"])
        self.assertEqual(await recall("昨日だけの相談覚えてる？"), ["1"])
        ids = [self.store.has_active_hash(i) for i in ("1", "0")]
        self.assertEqual(await recall("後者", ids), ["0"])
        self.assertEqual(await recall("違う、もっと前の方", ids[1:]), ["1"])
        c.llama_chat_once.return_value = "いいえ"
        self.assertFalse(await recall("昨日の引越しの相談覚えてる？"))
