"""Offline regression tests. No real profile, conversation log, model or network."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import tsumugi_spans as spans
from tsumugi_coord import (MAX_WRITE, UNCERTAIN, TsumugiCoordinator,
                          TsumugiL5Store, _is_webui_utility_request)


QUESTION = "もし友達が同じクラスじゃなかったらと思うと、ちょっと不安になっちゃう"


def proposal(i, kind="preference"):
    return {"index": i, "kind": kind, "confirm": False, "canonical_ja": "ignored"}


class SpanTests(unittest.TestCase):
    def test_context(self):
        for text in (QUESTION, "気になる人が来ないかもと思うと、少し寂しい",
                     "もし友達が初心者じゃなかったら、一緒に練習するのが少し不安",
                     "前は失敗が怖かったけど、今はもう怖くない", "友達が『明日行けないかも』って言ってた"):
            result = spans.select(text, spans.ranges(text), {"items": [proposal(0), proposal(0, "fact")]})
            self.assertEqual(result, [dict(start=0, end=len(text), kind="episode", confirm=True)])

    def test_reject_partial_invented_or_ambiguous(self):
        for text in ("その子と一緒にいたい", "それが好き", "猫が好き。" * 50, "もし明日が休日だったら"):
            self.assertEqual(spans.select(text, spans.ranges(text), {"items": [proposal(0)]}), [])
        for bad in (None, False, -1, 2, "0"):
            self.assertEqual(spans.select(QUESTION, spans.ranges(QUESTION), {"items": [proposal(bad)]}), [])

    def test_title(self):
        msg = [{"role": "user", "content": "Generate a short, concise title. User: " + QUESTION}]
        self.assertTrue(_is_webui_utility_request(msg, {}))


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = TsumugiL5Store("test", "test", pdir=Path(tmp.name))
        self.c = object.__new__(TsumugiCoordinator)
        self.c.slots = SimpleNamespace(active_store=self.store, active_slot_id="test", settings=self.store.settings)
        self.c.policy_epoch = 0
        self.c.n_embd = 3840
        self.c.pending = {}
        self.c.llama_encode_l5 = AsyncMock(return_value=(np.ones((2, 3840), np.float16), None, None))
        self.c.llama_chat_once = AsyncMock(return_value=json.dumps({"items": [
            proposal(0), proposal(0, "fact"), proposal(1)]}))

    async def finish(self, text, key="t1"):
        return await self.c.finish_memory(text, key, "test-tab", True, 0)

    async def test_exact_source_two_facts_retry_and_reopen(self):
        text = "紅茶が好きで、大きな音は苦手"
        self.assertEqual(2, len((await self.finish(text))["saved_ids"]))
        self.assertEqual(["紅茶が好き", "大きな音は苦手"],
                         [c.args[0] for c in self.c.llama_encode_l5.await_args_list])
        self.c.slots.active_store = TsumugiL5Store("test", "test", pdir=self.store.pdir)
        self.assertFalse((await self.finish(text))["saved_ids"])
        self.assertEqual(2, self.c.llama_encode_l5.await_count)
        self.assertEqual(1, self.c.llama_chat_once.await_count)
        self.assertEqual(2, len(self.c.store.get_active_items()))
        self.assertNotIn("紅茶".encode(), self.store.db_path.read_bytes())

    async def test_opposite_polarity(self):
        text = "ピアノは好き。ピアノは好きじゃない。"
        self.assertEqual(2, len((await self.finish(text))["saved_ids"]))

    async def test_consent_and_opt_out(self):
        await self.finish("紅茶が好き")
        self.assertTrue((await self.finish(QUESTION, "t2"))["needs_confirmation"])
        self.assertIn("test-tab", self.c.pending)
        await self.finish("これは覚えないで", "t3")
        self.assertFalse(self.c.pending)
        self.assertEqual(1, len(self.store.get_active_items()))
        self.store.settings["private_mode"] = True
        await self.finish("甘い物は苦手", "t4")
        self.assertEqual(1, self.c.llama_encode_l5.await_count)

    async def test_overflow_and_unverified_display(self):
        arr = np.ones((MAX_WRITE + 1, 3840), np.float16)
        self.c.llama_encode_l5.return_value = (arr, None, None)
        self.assertFalse((await self.finish("紅茶が好き"))["saved_ids"])
        self.assertEqual(MAX_WRITE+1, self.c.llama_encode_l5.await_args.kwargs["max_len"])
        self.c.llama_chat_once.return_value = "友達がいない"
        self.assertEqual(UNCERTAIN, await self.c.decode_l5_label(arr[:1], self.store.make_hash(QUESTION)))


if __name__ == "__main__":
    unittest.main()
