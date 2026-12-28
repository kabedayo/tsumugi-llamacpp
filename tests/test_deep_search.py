"""Offline tests: synthetic evidence, stubbed model and disposable memory only."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tsumugi_coord as coord
import tsumugi_deep as deep
import tsumugi_search as search
import tsumugi_store as store


class Investigation(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        pause = patch.object(deep, "QUERY_PAUSE", 0)
        pause.start()
        self.addCleanup(pause.stop)
        self.logs, self.notes = [], []
        self.first = ["目的", "価格", "評判", "注意点", "比較"]
        self.follow = ["改定", "保証", "販売店"]
        self.output = {"parts": [{"text": "比較の結果", "sources": [2, 1, 2]},
                                 {"text": "架空の出典", "sources": [10]}],
                       "unknown": "発売日は確認できませんでした。"}
        self.lookup = AsyncMock(side_effect=lambda q, **kw: [
            {"title": q, "url": "https://example.org/" + q + str(i)} for i in range(5)])
        self.read = AsyncMock(return_value="ページ本文")
        for name, mock in (("research_search", self.lookup), ("read_page", self.read)):
            patcher = patch.object(search, name, mock)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def run_turn(self):
        def answer(messages, **options):
            prompt = messages[0]["content"]
            if prompt == deep.WRITE:
                return json.dumps(self.output)
            if prompt == deep.REVIEW:
                return json.dumps({"missing": "", "queries": self.follow})
            return json.dumps(self.first)

        self.chat = AsyncMock(side_effect=answer)
        return await deep.investigate(self.chat, "この二つの差は？", [{"本人": "甲と乙"}],
                                      "2026-12-28", lambda q: q != "除外",
                                      self.notes.append, self.logs.append)

    async def test_full_round_context_budget_and_verified_links(self):
        answer = await self.run_turn()
        self.assertIn("甲と乙", self.chat.await_args_list[0].args[0][1]["content"])
        self.assertIn("ページ本文", self.chat.await_args_list[1].args[0][1]["content"])
        self.assertEqual(self.lookup.await_count, 8)
        self.assertEqual(self.read.await_count, 8)
        self.assertEqual(self.chat.await_count, 3)
        self.assertIn("additional=1", self.logs[-1])
        self.assertIn("上限", answer)
        self.assertIn("比較の結果 [1][2]", answer)
        self.assertEqual(answer.count("https://"), 2)
        self.assertNotIn("架空", answer)
        self.assertIn("確認できません", answer)

    async def test_sufficient_no_second_round(self):
        self.follow = []
        answer = await self.run_turn()
        self.assertEqual(self.lookup.await_count, 5)
        self.assertEqual(self.read.await_count, 5)
        self.assertIn("additional=0", self.logs[-1])
        self.assertNotIn("上限", answer)

    async def test_duplicate_unsafe_and_failed_pages(self):
        self.follow = [" 比較 ", "除外", "https://example.org"]
        self.read.return_value = ""
        answer = await self.run_turn()
        self.assertEqual(self.lookup.await_count, 5)
        self.assertEqual(self.chat.await_count, 2)
        self.assertIn("本文を確認できません", answer)
        self.assertNotIn("https:", answer)

    async def test_timeout_keeps_completed_evidence(self):
        async def read(url, q):
            if q == "比較":
                await asyncio.sleep(1)
            return "ページ本文"
        self.read.side_effect = read
        with patch.object(deep, "RESEARCH_SECONDS", 0.08):
            answer = await self.run_turn()
        self.assertIn("上限", answer)
        self.assertIn("example.org", answer)
        self.assertIn("比較の結果", answer)
        self.assertIn("pages=4", self.logs[-1])

    async def test_cancel_before_network(self):
        def stop(note):
            if "角度" in note:
                raise deep.ResearchStopped()
        with self.assertRaises(deep.ResearchStopped):
            await deep.investigate(AsyncMock(return_value=json.dumps(self.first)), "調べて", [],
                                   "2026-12-28", lambda q: True, stop, self.logs.append)
        self.lookup.assert_not_awaited()

    async def test_empty_plan_never_sends_raw_conversation(self):
        self.first = []
        answer = await self.run_turn()
        self.assertIn("絞れません", answer)
        self.lookup.assert_not_awaited()

    def test_private_destinations_and_bad_markdown(self):
        for addr in ("127.0.0.1", "::1", "10.0.0.2", "::ffff:127.0.0.1", "100.64.0.1"):
            with self.assertRaises(OSError):
                search._public_socket((None, None, None, None, (addr, 80)))
        self.assertFalse(deep._plain("![画像](https://example.org)"))
        self.assertFalse(deep._plain("[偽リンク](/local)"))

    def test_unrelated_results(self):
        self.assertFalse(deep._on_topic("Sony WH-1000XM6 評判", {"title": "Sony ホーム"}))
        self.assertTrue(deep._on_topic("Sony WH-1000XM6 評判", {"title": "WH1000XM6 について"}))
        self.assertFalse(deep._on_topic("Gemini 2.5 Pro 料金", {"title": "年賀状の料金"}))


class Providers(unittest.IsolatedAsyncioTestCase):
    def test_news_uses_article_not_tracking_redirect(self):
        rss = """<rss><channel><item><title>記事</title><link>https://www.bing.com/news/apiclick.aspx?url=https%3A%2F%2Fexample.org%2Ftest</link></item></channel></rss>"""
        self.assertEqual(search._parse_news(rss, 5)[0]["url"], "https://example.org/test")
        self.assertEqual(search._parse_news("bad xml", 5), [])

    async def test_engine_budget_and_throttle(self):
        class Throttle:
            async def __aenter__(self):
                self.status = 429
                return self
            async def __aexit__(self, *exc):
                pass

        budget = search.SearchBudget(2)
        with patch("aiohttp.ClientSession.get", return_value=Throttle()) as get:
            self.assertFalse(await search.research_search("甲", budget))
            self.assertFalse(await search.research_search("乙", budget))
            self.assertEqual(get.call_count, 2)
            self.assertTrue(budget.yahoo_limited and budget.bing_limited)
            self.assertEqual(budget.remaining, 0)

    def test_page_selection(self):
        groups = {"a": [{"title": "広告", "url": "https://rd.listing.yahoo.co.jp/x"},
                        {"title": "記事 https://a", "url": "https://a.example/x#frag"}],
                  "b": [{"title": "記事", "url": "https://a.example/x"},
                        {"title": "資料", "url": "https://b.example/b"}]}
        selected = deep._candidates(groups, set(), 5)
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[0][1], "https://a.example/x")
        html = "<nav>宣伝</nav><main>" + "説明" * 1200 + "本体価格は100円" + "</main>"
        text = search._passages(html, "本体価格", 900)
        self.assertNotIn("宣伝", text)
        self.assertIn("100円", text)


class CoordinatorPolicy(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.object(store, "BASE_DIR", Path(tmp.name)), patch.object(coord, "PureNumpyGates"):
            self.c = coord.TsumugiCoordinator("http://127.0.0.1", "synthetic", "test", "test", Path("unused"))
        self.c.ensure_llama = AsyncMock(return_value=True)
        self.c.finish_memory = AsyncMock(side_effect=AssertionError("unexpected write"))
        self.c.llama_encode_l5 = AsyncMock(side_effect=AssertionError("unexpected recall"))
        self.c.slots.settings.update(web_search=True, write_enabled=True, read_enabled=True)
        self.client = TestClient(TestServer(self.c.build_app()))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def send(self, question, **options):
        response = await self.client.post("/v1/chat/completions", headers={
            "X-Tsumugi-Deep": "1", "X-Tsumugi-Tab": "test", "X-Tsumugi-Turn": "turn"
        }, json={"messages": [{"role": "user", "content": question}], **options})
        self.assertEqual(response.status, 200)
        return (await response.json())["choices"][0]["message"]["content"]

    async def test_no_memory_even_with_writes_enabled(self):
        with patch.object(deep, "investigate", AsyncMock(return_value="資料の内容")) as investigate:
            self.assertEqual(await self.send("甲と乙の違いは？"), "資料の内容")
            investigate.assert_awaited_once()
        self.c.finish_memory.assert_not_awaited()
        self.c.llama_encode_l5.assert_not_awaited()
        self.assertEqual(self.c._counts()["active_total"], 0)
        self.assertFalse(self.c.deep_progress)

    async def test_external_search_guards(self):
        with patch.object(deep, "investigate", AsyncMock()) as investigate:
            await self.send("調べて", tsumugi_private=True)
            await self.send("パスワードを調べて")
            await self.send("記憶から消して")
            await self.send([{"type": "text", "text": "比較して"}, {"type": "image_url"}])
            self.c.slots.settings["web_search"] = False
            await self.send("調べて")
            investigate.assert_not_awaited()
