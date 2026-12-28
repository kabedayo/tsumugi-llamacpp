"""Offline coverage of image intent, metadata evidence, cached bytes and streaming."""
import html
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tsumugi_coord as coord
import tsumugi_search as search


class Relevance(unittest.TestCase):
    def test_adult_title_and_source_evidence(self):
        plan = search.ImageQuery.from_model("えろ 画像", "君の好きなえろ画像探して持ってきて〜")
        self.assertTrue(search.image_relevant(plan, {"title": "エロイラスト"}))
        self.assertFalse(search.image_relevant(plan, {"title": "えろ画像 ギャラリー – PPJA", "img": "https://example.org/a.jpg"}))
        self.assertFalse(search.image_relevant(plan, {"title": "JK 制服 エロ画像", "img": "https://example.org/a.jpg"}))
        candidate = {"title": "30代の成人女性 エロ画像", "img": "https://example.org/a.jpg",
                     "page": "https://example.org/gallery", "alt": "エロ 画像 に対する画像結果"}
        self.assertTrue(search.image_relevant(plan, candidate))
        self.assertFalse(search.image_relevant(plan, dict(candidate, page="https://other.example/gallery")))
        self.assertTrue(search.image_relevant(plan, dict(candidate, title="女性のグラビア エロ画像")))
        self.assertFalse(search.image_relevant(plan, dict(candidate, title="女子高生 制服グラビア エロ画像")))
        self.assertFalse(search.image_relevant(plan, {"title": "えろ 日本語教材"}))
        self.assertFalse(search.image_relevant(plan, {"title": "エロ画像", "snippet": "女子高生 制服"}))
        self.assertFalse(search.image_relevant(plan, {"title": "注文書テンプレート"}))
        self.assertFalse(search.image_relevant(plan, {"title": "ロリ エロイラスト"}))
        specific = search.ImageQuery.from_model("お姉さん えろ 画像", "君の好きなお姉さんのえろ画像を探して")
        self.assertFalse(search.image_relevant(specific, {"title": "エロイラスト"}))

    def test_reminders_require_local_image_context(self):
        ask = "君の好きなえろ画像探して持ってきて〜"
        miss = "探したけど、条件に合う画像を確認できませんでした。"
        promise = "探してみるね！ちょっと待ってて"
        nudge = "はやくない？検索してないでしょ"
        success = "![写真](/tsumugi/img/a.jpg)"

        def retry(*turns):
            messages = [dict(role=("user", "assistant")[i % 2], content=t) for i, t in enumerate(turns)]
            return coord._image_followup(messages, turns[-1])

        for reply in (miss, promise, success):
            self.assertEqual(retry(ask, reply, nudge), 0)
        self.assertEqual(retry(ask, miss, nudge, promise, "まだ？"), 0)
        self.assertEqual(retry("富士山の写真探して", promise, "写真は？"), 0)
        self.assertEqual(retry("富士山の写真ある？", promise, "まだ？"), 0)
        self.assertIsNone(retry(ask, success, "まだ？"))
        self.assertIsNone(retry(ask, miss, "もう一度天気を調べて"))
        self.assertIsNone(retry(ask, miss, "画像はいらない、検索して"))
        self.assertIsNone(retry(ask, miss, "明日の天気は？", promise, nudge))
        self.assertIsNone(retry("パスワードの画像探して", promise, nudge))
        self.assertIsNone(retry(nudge))

    def test_model_output_is_never_rewritten_or_split(self):
        values = ["初音ミク", "ピエロ 写真", "えろ画像", "別の語"]
        self.assertEqual(search.parse_queries(json.dumps(values), [], 3), values[:3])
        self.assertEqual(search.parse_queries('["ねこ", "ね こ", "富士山 写真"]',
                                              [{"query": "富士山　写真"}], 3), ["ねこ"])
        self.assertEqual(search.parse_queries('["", null, "https://example.org", "a@b"]', [], 3), [])
        with self.assertRaises(ValueError):
            search.parse_queries('{"query": "別の形式"}', [], 3)

    def test_old_attachment_paths_are_not_examples_for_the_model(self):
        for marker in ("!", "&#33;"):
            answer = "こちらです。\n\n" + marker + "[風景](/tsumugi/img/a.jpg)\n\n出典: [example](https://example.org)"
            self.assertEqual(coord._without_attachments(answer), "こちらです。")
        self.assertEqual(coord._without_attachments("普通の会話！"), "普通の会話！")

    def test_context_is_ordered_and_excludes_sensitive_turns_and_metadata(self):
        messages = [
            dict(role="system", content="system"),
            dict(role="user", content="古い発言"),
            dict(role="assistant", content="パスワード"),
            dict(role="user", content="京都の春"),
            dict(role="assistant", content="桜かな。![alt](/tsumugi/img/a.jpg)"),
            dict(role="user", content="その写真を探して"),
        ]
        recent = coord._search_context(messages, 5)
        self.assertEqual(recent, [{"本人": "京都の春"}, {"紡": "桜かな。"}])
        self.assertEqual(coord._search_context(messages, 1), [])

    def test_sense_preserves_model_terms_and_vetoes_wrong_domain(self):
        request = "ちゃんといろんな体位調べていちばん良いと思った体位とその画像持ってきて"
        recent = [{"本人": "成人向けの話"}, {"紡": "どれが好き？"}]
        plan = search.ImageQuery.from_model("対面 体位 画像", request, recent)
        self.assertEqual(plan.sense, "成人向け")
        self.assertEqual(plan.query, "対面 体位 画像")
        self.assertIsNone(search.ImageQuery.from_model("介護 体位", request, recent))
        self.assertFalse(search.image_relevant(plan, {"title": "対面 体位の一覧 側臥位と仰臥位"}))
        self.assertFalse(search.image_relevant(plan, {"title": "看護と性教育の対面体位"}))
        self.assertTrue(search.image_relevant(plan, {"title": "性行為 対面の体位のイラスト"}))
        care = search.ImageQuery.from_model("介護 体位", "介護での体位の写真を探して", recent)
        self.assertEqual(care.sense, "看護")
        self.assertTrue(search.image_relevant(care, {"title": "介護の体位変換"}))

    def test_bing_echo_is_not_evidence(self):
        plan = search.ImageQuery.from_model("富士山 写真", "富士山の写真探して")
        meta = {"murl": "https://example.org/img.jpg", "purl": "https://example.org/?q=富士山", "t": "無関係"}
        markup = '<a class="iusc" m="{}"><img alt="富士山 写真 に対する画像結果"></a>'.format(
            html.escape(json.dumps(meta)))
        item, = search._parse_bing_images(markup, 3)
        self.assertIn("富士山", item["alt"])
        self.assertFalse(search.image_relevant(plan, item))
        self.assertFalse(search.image_relevant(plan, dict(item, alt="夕方の富士山")))
        self.assertFalse(search.image_relevant(plan, dict(item, page="https://example.org/%E5%AF%8C%E5%A3%AB%E5%B1%B1")))
        self.assertFalse(search.image_relevant(plan, dict(item, title="富士山のイラスト素材")))
        self.assertFalse(search.image_relevant(plan, dict(item, title="富士山 注文書テンプレート")))

    def test_all_concepts_required(self):
        plan = search.ImageQuery.from_model("京都 桜 写真", "京都の桜の写真が見たい")
        self.assertFalse(search.image_relevant(plan, {"title": "大阪の桜"}))
        self.assertTrue(search.image_relevant(plan, {"title": "京都で桜を見る"}))

    def test_no_image_or_search_for_chatter(self):
        for text in ("今日の天気は？", "明日の予報を調べて見せて", "画像なしで天気を調べて"):
            self.assertFalse(coord._wants_images(text, coord._web_search_reason(text)))
        for text in ("おかえり", "富士山の写真っていいね", "昨日は画像検索してたよ"):
            self.assertIsNone(coord._web_search_reason(text))

    def test_transcode_and_reject_bad_bytes(self):
        buf = io.BytesIO()
        Image.new("RGBA", (2000, 160), (10, 20, 30, 100)).save(buf, "PNG")
        data = buf.getvalue()
        jpg = coord._display_jpeg(data, "image/png")
        with Image.open(io.BytesIO(jpg)) as image:
            image.load()
            self.assertEqual((image.format, image.mode, image.width), ("JPEG", "RGB", 1920))
        for body, mime in [(jpg[:1000], "image/jpeg"), (data, "image/jpeg"),
                           (data[:100], "image/png"), (b"<html>", "image/avif")]:
            with self.assertRaises((ValueError, OSError, SyntaxError)):
                coord._display_jpeg(body, mime)

    def test_only_coordinator_can_attach_images(self):
        def emit(content, stop=None):
            line = {"choices": [{"delta": {"content": content}, "finish_reason": stop}]}
            return coord._image_stream_line(b"data: " + json.dumps(line).encode(), "![ok](/tsumugi/img/a.jpg)")
        body = emit("!") + emit("[bad](https://example.org)") + emit("", "stop")
        self.assertEqual(body.count(b"![ok]"), 1)
        self.assertLess(body.index(b"![ok]"), body.index(b'"stop"'))
        self.assertNotIn(b'"content": "!"', body)


class Download(unittest.IsolatedAsyncioTestCase):
    async def test_no_external_query_for_mixed_age_sexual_request(self):
        chat = AsyncMock()
        with patch.object(search, "image_search", AsyncMock()) as lookup:
            plan, items, note = await coord._fetch_search_images(
                chat, "お姉さんとロリどっちが好きか？えろ画像調べて感想述べて。気に入った画像ここにもってきて", [])
        self.assertIsNone(plan)
        self.assertFalse(items)
        self.assertTrue(note)
        self.assertNotIn("![", note)
        chat.assert_not_awaited()
        lookup.assert_not_awaited()

    async def test_empty_search_is_bounded_and_logged(self):
        chat = AsyncMock(side_effect=['["富士山 写真","富士山 全景","富士山 山頂","余分"]',
                                      '["富士山 写真","富士山 絶景","富士山 朝日","余分"]'])
        with patch.object(search, "image_search", AsyncMock(return_value=[])) as lookup, \
                patch.object(coord, "log_op") as log:
            plan, items, note = await coord._fetch_search_images(chat, "その写真見せて", [{"本人":"富士山"}])
        self.assertEqual(chat.await_count, 2)
        self.assertIsNone(plan)
        self.assertFalse(items)
        self.assertIn("5回", note)
        self.assertEqual(lookup.await_count, 5)
        self.assertEqual(log.call_count, 5)
        for n, call in enumerate(lookup.await_args_list, 1):
            self.assertIn(f'query="{call.args[0]}" attempt={n} followup=0 raw=0 relevant=0 n=0',
                          log.call_args_list[n-1].args[0])
        data = json.loads(chat.await_args_list[1].args[0][1]["content"])
        self.assertEqual(data["直近の会話"], [{"本人":"富士山"}])
        self.assertEqual(data["本人の依頼"], "その写真見せて")
        self.assertEqual(data["前回の試行"][0], dict(query="富士山 写真", raw=0, relevant=0, n=0))

    async def test_retry_empty_then_filtered_then_success(self):
        chat = AsyncMock(side_effect=['["富士山 写真","富士山 全景"]', '["富士山 朝"]'])
        results = [[], [{"title": "富士山 全景のイラスト"}], [{"title": "富士山の朝"}]]
        with patch.object(search, "image_search", AsyncMock(side_effect=results)) as lookup, \
                patch.object(coord, "log_op") as log, patch.object(coord, "_prune_img_cache"), \
                patch.object(coord, "_download_one_image", AsyncMock(return_value="/tsumugi/img/a.jpg")) as download:
            plan, items, note = await coord._fetch_search_images(chat, "富士山の写真探して", [], followup=True)
        self.assertEqual([it["title"] for it in items], ["富士山の朝"])
        self.assertEqual(plan.query, "富士山 朝")
        self.assertFalse(note)
        self.assertEqual([call.args[0] for call in lookup.await_args_list], ["富士山 写真","富士山 全景","富士山 朝"])
        download.assert_awaited_once()
        for call, counts in zip(log.call_args_list, ("raw=0 relevant=0 n=0", "raw=1 relevant=0 n=0", "raw=1 relevant=1 n=1")):
            self.assertIn("followup=1 " + counts, call.args[0])
        self.assertEqual(log.call_count, 3)

    async def test_failed_download_then_stop_on_success(self):
        chat = AsyncMock(side_effect=['["ねこ"]', '["ねこ 画像"]'])
        with patch.object(search, "image_search", AsyncMock(return_value=[{"title": "ねこ"}])) as lookup, \
                patch.object(coord, "_prune_img_cache"), \
                patch.object(coord, "_download_one_image", AsyncMock(side_effect=[None, "/tsumugi/img/a.jpg"])):
            _, items, note = await coord._fetch_search_images(chat, "ねこの画像探して", [])
            self.assertTrue(items)
            self.assertFalse(note)
        self.assertEqual(lookup.await_count, 2)

    async def test_reject_before_download_and_never_pad(self):
        results = [{"title": "日本語の名詞表"}, {"title": "注文書テンプレート"}, {"title": "富士山"}]
        chat = AsyncMock(return_value='["富士山 写真"]')
        with patch.object(search, "image_search", AsyncMock(return_value=results)), \
                patch.object(coord, "_prune_img_cache"), \
                patch.object(coord, "_download_one_image", AsyncMock(return_value="/tsumugi/img/a.jpg")) as download:
            _, items, _ = await coord._fetch_search_images(chat, "富士山の写真探して", [])
            self.assertEqual([it["title"] for it in items], ["富士山"])
            download.assert_awaited_once()
            chat.assert_awaited_once()

    async def test_no_fabricated_search_on_bad_output(self):
        for output in ('oops', '[]', '["パスワード"]', '["a@b"]'):
            with patch.object(search, "image_search", AsyncMock()) as lookup:
                _, items, note = await coord._fetch_search_images(AsyncMock(return_value=output), "その画像を見せて", [])
                self.assertFalse(items)
                self.assertIn("探せません", note)
                lookup.assert_not_awaited()

    async def test_text_query_is_a_single_model_choice(self):
        chat = AsyncMock(return_value='["金沢 明日 天気","東京"]')
        self.assertEqual(await coord._model_queries(chat, "明日の金沢の天気は？", [], [], images=False),
                         ["金沢 明日 天気"])


if __name__ == "__main__":
    unittest.main()
