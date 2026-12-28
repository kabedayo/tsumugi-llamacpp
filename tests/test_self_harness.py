"""No user profiles. Exercise policy and failure paths independently of GPU sampling."""

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tsumugi_self as h
import tsumugi_store as store
import tsumugi_recall as recall


class Policy(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        with patch.object(store, "BASE_DIR", Path(root.name)):
            self.slots = store.TsumugiSlotManager("test", "test")
        self.now = datetime(2026, 12, 28, 21, 36, tzinfo=recall.JST)

    def test_settings_are_local(self):
        self.slots.update_settings({"opening": True, "write_enabled": False})
        self.slots.create_slot("別枠")
        self.assertFalse(self.slots.settings["opening"])
        self.assertTrue(self.slots.settings["write_enabled"])
        self.slots.update_settings({"private_mode": True})
        self.slots.select_slot("main")
        self.assertFalse(self.slots.settings["private_mode"])
        self.assertTrue(self.slots.settings["opening"])
        self.assertFalse(self.slots.settings["write_enabled"])

    def test_quiet(self):
        end = h.command("今日は静かにして", self.now)["quiet_until"]
        self.assertEqual(end, (self.now + timedelta(days=1)).replace(hour=0, minute=0).timestamp())
        self.assertFalse(h.command("先に話しかけるのはやめて", self.now)["opening"])
        self.assertNotIn("opening", h.command("もっと自分から話して", self.now))
        self.assertIsNone(h.command("「今日は静かにして」って言って", self.now))

    def test_negative_examples(self):
        for q, a in [
            ("猫が好き", "いいね。"),
            ("紡は赤派だよね？", "私は赤派だよ。"),
            ("この台詞を読んで", "私は青が好き。"),
            ("僕におすすめは？", "私は青を選ぶよ。"),
            ("花が好き", "あなたは花が好きなんだね。"),
            ("さっきは何を選んだ？", "私は青。"),
        ]:
            self.assertFalse(h.choice_parts(q, a))
        for topic in ("通院の予定", "恋愛の相談", "裸の写真", "カメラで撮った検査結果"):
            self.assertFalse(h.safe(topic))

    async def test_receipt_and_privacy_guards(self):
        st = self.slots.active_store
        c = SimpleNamespace(store=st, policy_epoch=4, finish_memory=AsyncMock())
        for private, write, epoch in [(True, True, 4), (False, False, 4), (False, True, 3)]:
            st.update_settings({"private_mode": private})
            c.empty_result = lambda: dict(saved_ids=[])
            await h.after(c, "どれ？", "私なら青。", "opaque", {}, epoch, {}, (), "client", write, True, write)
        c.finish_memory.assert_not_called()
        self.assertFalse(st.list_memories())
        self.assertFalse(h.eligible(st, self.now, True))

    async def test_generated_text_is_never_the_source(self):
        c = SimpleNamespace(llama_chat_once=AsyncMock(return_value='{"self":[99],"topic":"invented"}'))
        _, quote = await h.classify(c, "どれ？", "私なら青。", ["私なら青。"])
        self.assertFalse(quote)
