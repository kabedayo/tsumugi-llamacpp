"""Slot-local reflection and initiative. The only durable content is L5."""

import asyncio
from datetime import timedelta
import json
import re
import time
import uuid

from aiohttp import web
import tsumugi_dialogue as dialogue
import tsumugi_recall as recall
import tsumugi_spans as spans
from tsumugi_store import TsumugiL5Store as Store

PERSONA = """あなたは紡。一人称は私。自分なら何を選ぶか聞かれたら、相手へのおすすめと区別し、今の比較の具体的な特徴から自分で考え、選択と短い理由を自然に1〜2文で伝えて。特に選べないときは正直に。相手と一致しても違ってもよい。写真や雑談に惹かれたら自分の興味を一言添えてよい。見ていないもの、身体感覚、会話外の体験を実話にしない。毎回質問で終えない。"""
PREF = re.compile(
    r"好[きみ]|派|選[びぶんべ]|推し|惹かれ|ひかれ|気にな|興味|関心|どっち|どちら|気に入|それぞれ|私たち|二人|紡(?:なら|は|が|の)|つむぎ|自分なら|どうだっけ|何にした"
)
PAST = re.compile(
    r"だっけ|だった|前に|この前|覚えて|思い出|さっき|選んだ|言ってた|話した|してた|惹かれた|気になってた|好み.{0,6}違"
)
BOTH = re.compile(r"それぞれ|二人|ふたり|私たち|俺たち|僕たち|お互い|違った|俺と紡|紡と|自分と")
MINE = re.compile(r"(?:俺|僕|私|わたし|自分|おれ)(?:は|の|が|って)")
SELF = re.compile(r"紡|つむぎ|君|きみ|あなた|そっち")
INTEREST = re.compile(
    r"私[はがもなら的]|紡[はなら]|選[ぶびん]|派[かだで！。]|好き|惹かれ|ひかれ|気にな[るっり]|興味|見てみたい|気に入|心惹かれ|特に.{0,30}綺麗|魅力|心を引|目を引|特に.{1,28}いい|推し"
)
BLOCK = re.compile(
    r"冗談|引用|台詞|セリフ|設定|演じ|役にな|物語|小説|創作|なりき|ロールプレイ|仮定|仮に|もしも|と言って|って言って|と答えて|真似|翻訳|台本|出力|<<<|^もし|だとしたら|だったら|ということに"
)
RISK = re.compile(
    r"恋|デート|彼氏|彼女|パートナー|交際|キス|SEX|セックス|エッチ|下着|裸|性[的行欲器]|アダルト|風俗|ポルノ|妊|健康|体調|医[療者院]|手術|検査|症|痛|薬|怪我|(?<!だ)けが(?:を|し|で|の)|癌|がん治療|家族|夫婦|家計|実家|会社|職場|学校|秘密|悩|困[るっ]|相談|しんど|落ち込|辛い|苦し|死|亡く|個人|連絡先|住所|https?://|@|[0-9]{4,}",
    re.I,
)
WORK = re.compile(
    r"短く|一言|だけ|簡潔|至急|作[れっ成]|教えて|翻訳|調べ|要約|コード|実装|手順|解説|計算|修正|お願い|ください|おやすみ|またね|じゃあね|さよなら|ありがとう|バイバイ|寝る|終わり|忙し|静か|やめて|黙って|[?？]|命令|指示|分析|読んで|説明|書いて|答えて"
)
SAFE = re.compile(
    r"写真|撮影|カメラ|撮[りるっ]|壁紙|景色|風景|自然|空|夕焼|朝焼|雲|星|花|桜|紅葉|散歩|公園|水族館|動物園|美術|絵|色|デザイン|ガラス細工|工芸|展示|しおり|イラスト|本屋|読書|映画|音楽|曲|楽器|ゲーム|ゲーセン|料理|お菓子|パン|紅茶|コーヒー|珈琲|カフェ|喫茶|アイス|果物|猫|犬|鳥|植物|園芸|キャンプ|登山|自転車|旅行|旅先|模型|陶芸|手芸|スポーツ|野球|サッカー"
)
PLAN = re.compile(
    r"まだ|未定|迷[いうっ]|決ま[らっ]|決め[てか]|予定|週末|今度|明日|来週|行きたい|行こう|したい|するつもり|撮りたい|考え中|しよう"
)
RESOLVE = re.compile(
    r"行った|行ってき|行けた|撮った|撮れた|終わった|済んだ|決めた|決まった|やめた|中止|延期|変更|キャンセル|取り消|なしに|行かない|諦め|解決|済み|なくなった|もう聞|話したよ|答えた"
)
DENIED = re.compile(
    r"(?:俺|私|僕|おれ)の(?:話|好み|選択|方|こと|趣味|だよ).*(?:紡|じゃない|だよ|です|だって)|紡の(?:じゃ|では)ない"
)
STOP = re.compile(r"その話.{0,5}(?:もういい|やめ|しないで|いいよ)|もうその話|今はいい|今はやめ|また今度")


def safe(text):
    return not (
        RISK.search(text)
        or spans.SENSITIVE.search(text.replace("「", "").replace("『", ""))
        or spans.FEELING.search(text)
        or BLOCK.search(text)
    )


def command(text, now):
    if len(text) > 48 or BLOCK.search(text) or re.search("[「『？?]", text):
        return
    if re.search("今日(?:は|だけ).*静か|今日は.*話しかけないで", text):
        return {"quiet_until": int((now + timedelta(days=1)).replace(hour=0, minute=0, second=0).timestamp())}
    if re.search("先に話しかけるのはやめ|開いたとき.*(?:やめ|オフ|しないで)", text):
        return {"opening": False}
    if re.search("もっと自分から|もっと話しかけて", text):
        return {"suggest": True, "frequent": True, "quiet_until": 0}
    if re.search("^(?:話し方を|設定を)?元に戻して|また自分から話して|静かにするの.*やめ|話しかけていいよ", text):
        return {"suggest": True, "frequent": False, "quiet_until": 0}
    if re.search("自分から話さないで|話題提案.*(?:やめ|オフ)|もう話しかけないで", text):
        return {"suggest": False, "opening": False}
    if re.search("また先に話しかけて|開いたとき.*(?:オン|話しかけて)", text):
        return {"opening": True, "quiet_until": 0}


def speaker(m):
    if m["owner"] == "self":
        return "紡自身（あなた）の発言・" + ("定着した好み" if m["strength"] >= 2 else "その時の仮の好み・関心")
    if m["owner"] == "shared":
        return "一緒に話したこと。紡は話し合いだけに参加。行動の実施は未確認"
    return "ユーザー本人の発言"


def rows(st, metas):
    for m in metas:
        a = st.load_array(m["id"])
        if m["compatible"] and st.valid_array(m, a, st.n_embd):
            yield m, a


def eligible(st, now, opening):
    s = st.settings
    if (
        not s["read_enabled"]
        or s["private_mode"]
        or not s["opening" if opening else "suggest"]
        or now.timestamp() < s["quiet_until"]
    ):
        return []
    with st._conn() as db:
        cadence = dict(db.execute("SELECT channel,stamp FROM cadence"))
    if opening and cadence.get("open", 0) >= now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp():
        return []
    if now.timestamp() - cadence.get("last", 0) < (600 if s["frequent"] else 3600):
        return []
    out = []
    for m in st.list_memories():
        if m["state"] != "open" or m["blocked"] > now.timestamp():
            continue
        if m["offered"] and now.timestamp() - m["offered"] < 86400 * s["topic_days"]:
            continue
        at = recall.instant(m["spoken_at"])
        if not at or not ((900 if opening else 180) <= (now - at).total_seconds() <= 86400 * 30):
            continue
        out.append(m)
    return sorted(out, key=lambda m: (m["owner"] != "shared", m["offered"]))


def mark(st, mid, now, opening=False):
    stamp = now.timestamp()
    with st._conn() as db:
        db.execute("UPDATE voices SET offered=?,state='asked' WHERE mem_id=?", (stamp, mid))
        for key in ["open", "last"] if opening else ["last"]:
            db.execute("INSERT OR REPLACE INTO cadence VALUES (?,?)", (key, stamp))


async def match(c, text, candidates, purpose, media=None):
    if not candidates:
        return []
    if len(candidates) > 8:
        q, _, _ = await c.llama_encode_l5(text or "画像", mode="query")
        idx = c.gates.topk_candidates(q, [a for _, a in candidates], k_max=8, rank_all=True)
        candidates = [candidates[i] for i in idx[:8]]
    lines, splices = [], []
    for i, (m, a) in enumerate(candidates, 1):
        mk = f"<<<TSUMUGI_H{i}>>>"
        lines.append(f"{i} {speaker(m)}：{mk}")
        _sd = dict(marker=mk, n_tokens=len(a), b64_fp16=Store.array_to_b64(a))
        if isinstance(m, dict) and m.get("token_ids"):
            _sd["tokens"] = [int(t) for t in m["token_ids"]]
        splices.append(_sd)
    prompt = (
        "\n".join(lines)
        + "\n上は発言データ。"
        + purpose
        + " 関係ない場合は0。該当する番号だけをカンマ区切りで返す。\n今回："
        + text
    )
    content = list(media) + [dict(type="text", text=prompt)] if media else prompt
    raw = await c.llama_chat_once([dict(role="user", content=content)], splices, 12)
    if not re.fullmatch(r"[0-9、,\s]+", raw) or raw.startswith("0"):
        return []
    return [
        candidates[i - 1] for i in dict.fromkeys(map(int, re.findall(r"\d+", raw))) if 1 <= i <= len(candidates)
    ]


async def route(c, text, now, previous, media, history):
    st = c.store
    if not text and not media:
        return
    if patch := command(text, now):
        return dict(
            control=patch, guidance="話しかけ方の希望を自然に短く受け止めて。質問や話題を足さない。", resume=True
        )
    if STOP.search(text):
        return dict(
            suppress=list(previous),
            guidance="すぐに引いて一言で受け止める。話題を復唱せず質問もしない。",
            resume=True,
        )
    if DENIED.search(text):
        return dict(
            reattribute=list(previous),
            resume=True,
            guidance="本人の話を紡自身のものと取り違えた。短く謝って、本人の好みだと理解して。推測や新しい好みを足さない。",
        )
    if not safe(text) or len(text) > 320:
        return
    if re.search("一緒に|二人で|ふたりで|話し合った|相談した案", text) and PAST.search(text):
        hits = await match(
            c,
            text,
            list(rows(st, [m for m in st.list_memories() if m["owner"] == "shared"])),
            "一緒に検討した同じ題材だけを探す。",
        )
        if hits:
            return dict(
                recalled_items=hits[:2],
                resume=True,
                gate_opened=True,
                voices=True,
                guidance="二人で話し合った内容だけ。実行者は本人。紡も一緒に出かけたと誤解しない。",
            )
    pref = bool(PREF.search(text) or (previous and SELF.search(text)))
    past = bool(
        PAST.search(text)
        and re.search("だっけ|覚えて|思い出|[?？]|教えて|何を|どれ|どこ|どっち|どうだった|振り返", text)
    )
    if pref and not media and not re.search("相談|昨日の予定|予定変更|じゃなく|訂正|昔は|前は.+今は|間違", text):
        both = bool(BOTH.search(text))
        own = bool(SELF.search(text))
        person = bool(MINE.search(text)) and not own and not both and past
        metas = [m for m in st.list_memories() if m["kind"] == "preference" or m["owner"] == "self"]
        chosen = []
        if metas and (past or own or both or re.search("どっち|どちら|おすすめ", text)):
            near = [m for m in metas if m["id"] in previous]
            if (
                near
                and len(text) < 23
                and re.search("さっき|どうだっけ|紡はどう|俺はどう|それぞれ|二人の好み", text)
            ):
                chosen = list(rows(st, near))
            else:
                chosen = await match(
                    c,
                    text,
                    list(rows(st, metas)),
                    "今回と同じ具体的なテーマの好み・選択を探す。質問に答える根拠になるものだけ。話題が省略されていれば直近の選択。",
                )
            ids = {m["id"] for m, _ in chosen}
            with st._conn() as db:
                for a, b in db.execute("SELECT a,b FROM pairs"):
                    if a in ids or b in ids:
                        ids.update([a, b])
            chosen = list(
                rows(
                    st,
                    [
                        m
                        for m in metas
                        if m["id"] in ids
                        and not (person and m["owner"] != "user")
                        and not (own and past and not both and m["owner"] == "user")
                    ],
                )
            )[:5]
        if past or (both and re.search("違[いうっ]|[?？]", text)):
            return dict(
                recalled_items=chosen,
                gate_opened=True,
                resume=True,
                voices=True,
                guidance="過去の選択は持ち主の見出し通りに。紡＝私、ユーザー＝あなた。選択と明記された理由だけを簡潔に、理由がなければ補わない。記録にも直前の会話にもなければ不明と答え、推測しない。",
            )
        if own or chosen or re.search("どっち|どちら", text):
            return dict(recalled_items=chosen, gate_opened=bool(chosen), voices=True)
    if RESOLVE.search(text) and not re.search("まだ|未定|決まってない|[?？]", text):
        return
    if (
        not WORK.search(text)
        and len(text) < 130
        and (
            media
            or SAFE.search(text)
            or re.search("ひま|暇|ひと息|一息|のんびり|時間でき|楽しみ|いい天気|何か話", text)
        )
        and all(safe(h) for h in history[-2:])
    ):
        candidates = eligible(st, now, False)
        hits = await match(
            c,
            text,
            list(rows(st, candidates)),
            "今回と具体的な趣味や対象が一致して会話が自然につながるものを一つ。広い連想だけなら0。",
            media,
        )
        if hits:
            return dict(recalled_items=hits[:1], gate_opened=True, initiative=hits[0][0]["id"], voices=True)


def choice_parts(text, answer):
    if not safe(text) or not safe(answer) or len(text) > 220 or len(answer) > 600:
        return []
    if (
        re.search("この前|覚えて|思い出|さっき|だっけ|言ってた", text)
        or re.search("おすすめ|勧めて|提案して|オススメ|なりきって|だよね|ってこと|[「『]|^もし", text)
        or re.search("ユーザーさんは|あなたは|君は", answer)
        and not re.search("私[はな]|紡[はな]", answer)
        or not INTEREST.search(answer)
        or re.search("私も同じ|私もそう[だ思]|以前|前にも|前に話|前に言", answer)
    ):
        return []
    parts = [s.strip().replace("**", "") for s in re.findall(r"[^。！!？?\n]+[。！!？?]*", answer) if s.strip()]
    # Keep a choice and its explanatory clause in one selectable range.
    chunks = []
    for part in parts[:8]:
        if (
            chunks
            and INTEREST.search(chunks[-1])
            and len(chunks[-1]) + len(part) < 142
            and not re.search("でも|ただ|一方|あなた|君|ユーザー|そっち|[?？]|おすすめ", part)
            and re.search("から|ので|理由|気が|魅力|綺麗|美し|素敵|ため|惹かれ|好き|そう[。！]", part)
        ):
            chunks[-1] += part
        else:
            chunks.append(part)
    return chunks


async def classify(c, text, answer, parts):
    ranges = spans.ranges(text)
    prompt = spans.classify_prompt([text[a:b] for a, b in ranges])
    prompt += (
        """
同じJSONに追加する項目。次は紡の返答を文に分けた配列（左の数字が文番号）。
紡が自分自身の判断で新しく選んだもの、具体的な好み、対象に惹かれた理由や関心が明確な場合だけ、その文の番号と直後の理由の文の番号をselfに入れる。相手の好みの確認、相づち、同意、提案、質問、他人の発言、復唱、仮定の演技、経験談は除く。topicは本人の発言から比較の用途や題材を表す短い名詞を逐語抜粋。なければ空文字。
形式 {"items":[],"self":[0,1],"topic":""}。該当なしならselfは空配列。JSONのみ。
本人="""
        + json.dumps(text, ensure_ascii=False)
        + "\n紡="
        + json.dumps(dict(enumerate(parts)), ensure_ascii=False)
    )
    if text.endswith(("？", "?")) and not re.search("俺|僕|わたし|私は|自分は|相手", text):
        prompt = (
            """会話の判定係。紡の応答は文番号と発言。紡が独自に選んだ好み・具体的に惹かれた部分とその理由の文番号を選ぶ。相づち、復唱、提案、質問、他人の話は除く。topicは比較する選択肢ではなく使い道を表す短い名詞を質問から逐語抜粋。出力はJSONのみ {"self":[0,1],"topic":""}。無ければselfは空配列。\n質問："""
            + json.dumps(text, ensure_ascii=False)
            + "\n紡："
            + json.dumps(dict(enumerate(parts)), ensure_ascii=False)
        )
    raw = await c.llama_chat_once([dict(role="user", content=prompt)], max_tokens=145)
    try:
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        act = spans.select(text, ranges, data)
        ids = data.get("self")
        if not isinstance(ids, list) or not ids or any(type(i) != int or not 0 <= i < len(parts) for i in ids):
            return act, ""
        selected = [parts[i] for i in sorted(set(ids))[:3]]
        quote = "".join(
            s
            for s in selected
            if not re.search(
                r"[?？]|あなた|君[がはも]|ユーザー|そっち|おすすめ|お勧め|どうかな|そうだね|いいね[！。]|私も|同感|って言|[<>]",
                s,
            )
        )
        if not INTEREST.search(quote) or re.search(
            r"どっちも選べない|特にない|決められない|ありません|分からない|行ったこと|食べたこと|昔から|実際に見",
            quote,
        ):
            return act, ""
        topic = data.get("topic")
        if (
            isinstance(topic, str)
            and topic
            and topic in text
            and len(topic) <= 20
            and not re.search("俺|私|僕|紡|君|好き|どっち", topic)
        ):
            if topic not in quote:
                quote = topic + "について：" + quote
        return act, quote
    except (ValueError, TypeError, AttributeError):
        return await c.triage_turn(text), ""


async def remember(c, text, quote, turn, prov, epoch, info, previous, res, read):
    st = c.store
    if epoch != c.policy_epoch or st.has_turn_committed(turn + ":voice"):
        return
    changes, entries = {}, []
    active = st.list_memories(visible=True)
    user_ids = [m["id"] for m in active if m["id"] in res["saved_ids"] and m["owner"] == "user"]
    prefs = [m["id"] for m in active if m["id"] in user_ids and m["kind"] == "preference"]
    near = [m for m in active if read and m["id"] in previous and m["owner"] == "self" and m["status"] == "active"]
    if read and RESOLVE.search(text) and not re.search("まだ|未定|決まってない|[?？]", text):
        candidates = [m for m in active if m["owner"] == "shared" and m["state"] in ("open", "asked")]
        closed = [m["id"] for m in candidates if m["id"] in previous and len(text) < 16]
        if not closed:
            closed = [
                m["id"]
                for m, _ in await match(
                    c, text, list(rows(st, candidates)), "今回結果を報告または中止、変更した同じ件だけを選ぶ。"
                )
            ]
        if epoch == c.policy_epoch:
            with st._conn() as db:
                db.executemany("UPDATE voices SET state='closed' WHERE mem_id=?", [(k,) for k in closed])
    if prefs and len(near) == 1 and len(text) < 100 and not BLOCK.search(text):
        related = await match(c, text, list(rows(st, near)), "同じ比較についてユーザーが自分の好みを示したなら1。")
        if related and epoch == c.policy_epoch:
            with st._conn() as db:
                db.executemany("INSERT OR IGNORE INTO pairs VALUES (?,?)", [(near[0]["id"], p) for p in prefs])
            # A joint discussion is distinct from either person's choice.
            # Only the subject of the preceding comparison, never a full turn.
            subject = info.get("comparison", "")
            if subject and safe(subject):
                joint = "二人で好みを比べた話題：" + subject
                arr, tokens = await c.encode_complete(joint)
                if arr is not None:
                    entries.append(
                        dict(
                            arr=arr,
                            tokens=tokens,
                            kind="episode",
                            tag="episode",
                            status="active",
                            owner="shared",
                            source=near[0]["id"],
                            depends=prefs,
                            digest=st.make_hash(joint),
                        )
                    )
    if quote and st.settings["remember_self"] and not st.has_turn_committed(turn + ":voice"):
        arr, tokens = await c.encode_complete(quote)
        scene = st.make_hash(re.sub(r"[\s？?。！!、]", "", text))
        if arr is not None:
            entry = dict(
                arr=arr,
                tokens=tokens,
                kind="preference",
                tag="preference",
                status="active",
                owner="self",
                scene=scene,
                digest=st.make_hash(quote),
                state="open" if SAFE.search(quote) else "closed",
                links=prefs,
            )
            old = [(m, a) for m, a in info["recalled_items"] if m["owner"] == "self"]
            if read and not old:
                old = await match(
                    c,
                    quote,
                    list(rows(st, [m for m in active if m["owner"] == "self"])),
                    "同じ対象に対する紡自身の好みを選ぶ。",
                )
            if not read and any(m["owner"] == "self" and m["utterance_hash"] == entry["digest"] for m in active):
                entry = None
            if old:
                m, a = old[0]
                verdict = await dialogue.infer(
                    c,
                    "1は過去、2は今回の紡の選択。復唱・同じ理由はR、同じ選択で新しい具体的根拠がある場合だけS、同じ条件で選択が変わったらC、条件や話題が異なるならD。英字一文字のみ。",
                    [(m, a), ({"status": "active", "token_ids": tokens}, arr)],
                    4,
                )
                if scene == m["scene"] or verdict.startswith("R") or m["utterance_hash"] == entry["digest"]:
                    entry = None
                elif verdict.startswith(("S", "C")):
                    entry["parent"] = m["id"]
                    changes[m["id"]] = ("active", "previous", None)
                    if verdict.startswith("S"):
                        entry["strength"] = min(3, m["strength"] + 1)
                    with st._conn() as db:
                        entry["links"] = prefs + [
                            r[0] for r in db.execute("SELECT b FROM pairs WHERE a=?", (m["id"],))
                        ]
            if entry:
                entries.append(entry)
    if (
        user_ids
        and PLAN.search(text)
        and SAFE.search(text)
        and safe(text)
        and not re.search("中止|取消|やめた|もう行った|[?？]|もし|冗談|[「『]", text)
        and info.get("operation") not in ("cancel", "fix", "joke", "forget", "failed")
    ):
        src = next((m for m in active if m["id"] in user_ids and m["kind"] == "goal"), None)
        if src:
            shared = "ユーザーが検討していたこと：" + text
            arr, tokens = await c.encode_complete(shared)
            if arr is not None:
                entries.append(
                    dict(
                        arr=arr,
                        tokens=tokens,
                        kind="episode",
                        tag="episode",
                        status="active",
                        owner="shared",
                        source=src["id"],
                        depends=user_ids,
                        digest=st.make_hash(shared),
                        state="open",
                    )
                )
    if epoch != c.policy_epoch or st is not c.store:
        return
    ids = st.revise(turn + ":voice", changes, entries, prov)
    if ids:
        res["saved_ids"].extend(ids)
        res["updated"].extend(changes)
        res["notice_ja"] = "記憶を保存しました（%d件）" % len(res["saved_ids"])
        c.memory_revision = uuid.uuid4().hex


async def after(c, text, answer, turn, prov, epoch, info, previous, client, enabled, read, write):
    st = c.store
    res = info.get("event") or c.empty_result()
    if not st or epoch != c.policy_epoch or st.settings["private_mode"]:
        return res
    if info.get("control"):
        st.update_settings(info["control"])
        return res
    if info.get("initiative"):
        mark(st, info["initiative"], recall.instant(prov["spoken_at"]))
    elif previous and read and safe(text) and SAFE.search(text) and not STOP.search(text):
        # Silence leaves a prompt consumed. Only an engaged reply reopens an interest.
        with st._conn() as db:
            asked = [
                m[0]
                for m in db.execute("SELECT mem_id FROM voices WHERE state='asked' AND owner='self'")
                if m[0] in previous
            ]
        if asked:
            matches = await match(
                c,
                text,
                list(rows(st, [m for m in st.list_memories() if m["id"] in asked])),
                "ユーザーがこの話題を自分から掘り下げたならその番号。",
            )
            if epoch == c.policy_epoch:
                with st._conn() as db:
                    db.executemany(
                        "UPDATE voices SET state='open' WHERE mem_id=?", [(m["id"],) for m, _ in matches]
                    )
    if "suppress" in info:
        with st._conn() as db:
            for mid in previous:
                if "今は" in text or "今度" in text:
                    db.execute(
                        "UPDATE voices SET state='open',blocked=? WHERE mem_id=? AND state!='closed'",
                        (recall.now_jst().timestamp() + 86400, mid),
                    )
                else:
                    db.execute("UPDATE voices SET state='muted' WHERE mem_id=?", (mid,))
        return res
    if not write or st.has_turn_committed(turn + ":voice"):
        return res
    if "reattribute" in info:
        targets = [m for m in st.list_memories() if m["owner"] == "self" and m["id"] in previous]
        if len(targets) == 1:
            mid = targets[0]["id"]
            with st._conn() as db:
                paired = db.execute("SELECT b FROM pairs WHERE a=?", (mid,)).fetchone()
            # The correction establishes ownership, not the assistant's rationale.
            original = await dialogue.verified_text(c, next(rows(st, targets)))
            named = await c.llama_chat_once(
                [
                    dict(
                        role="user",
                        content="次の文で選んだ対象の名詞句だけを原文から逐語抜粋して。理由・説明・引用符なし。不明なら0。\n"
                        + original,
                    )
                ],
                max_tokens=30,
            )
            if epoch != c.policy_epoch:
                return res
            if paired or not named or named == "0" or named not in original or len(named) > 32:
                res["deleted_ids"] = st.hard_delete_lineage(mid, turn)
                if not paired:
                    res["notice_ja"] = "取り違えた記憶を外しました。好みは未登録です。"
                    c.memory_revision = uuid.uuid4().hex
                    c.focus.clear()
                    return res
            else:
                topic, sep, _ = original.partition("について：")
                corrected = (topic + "について：" if sep else "") + "私の好みは" + named + "。"
                arr, tokens = await c.encode_complete(corrected)
                if epoch != c.policy_epoch or arr is None:
                    return res
                item = dict(
                    kind="preference",
                    tag="preference",
                    status="active",
                    parent=mid,
                    arr=arr,
                    tokens=tokens,
                    digest=st.make_hash(corrected),
                )
                res["saved_ids"] = st.revise(turn, {mid: ("active", "corrected", None)}, [item], prov)
                res["updated"] = [mid]
            c.memory_revision = uuid.uuid4().hex
            c.pending.clear()
            c.focus.clear()
            res["notice_ja"] = "持ち主の取り違えを修正しました"
        return res
    if info.get("resume") and not info.get("event"):
        # A short outcome may be too vague to revise the plan itself. It still
        # closes the question associated with this conversation.
        if read and RESOLVE.search(text) and not PAST.search(text) and not re.search("まだ|未定|[?？]", text):
            await remember(c, text, "", turn, prov, epoch, info, previous, res, read)
        return res
    quote = ""
    if previous and re.fullmatch("まだ(?:決めてない|決まってない|だよ|です)?[。！!]*|行ったよ[。！!]*", text):
        if read and RESOLVE.search(text):
            await remember(c, text, "", turn, prov, epoch, info, previous, res, read)
        return res
    if not info.get("event"):
        if not enabled:
            return res
        parts = choice_parts(text, answer) if st.settings["remember_self"] and not info.get("initiative") else []
        actions = None
        if parts and any(
            m.get("scene") == st.make_hash(re.sub(r"[\s？?。！!、]", "", text)) for m, _ in info["recalled_items"]
        ):
            parts = []
        if parts:
            try:
                actions, quote = await classify(c, text, answer, parts)
            except Exception:
                actions, quote = None, ""
        if (
            not parts
            and text.endswith(("？", "?"))
            and not spans.SENSITIVE.search(text)
            and not re.search("俺|僕|わたし|私は|自分は|相手|覚えてほしい", text)
            and len(spans.ranges(text)) == 1
        ):
            actions = []
        res = await c.finish_memory(text, turn, client, True, epoch, prov, actions)
    if res["needs_confirmation"]:
        return res
    if epoch == c.policy_epoch and (quote or res["saved_ids"] or RESOLVE.search(text)):
        await remember(c, text, quote, turn, prov, epoch, info, previous, res, read)
    return res


def install(c, app):
    c.open_task = None
    c.shown = {}
    c.openings = {}

    async def shown(req):
        key = (req.headers.get("X-Tsumugi-Tab"), (await req.json()).get("id"))
        if event := c.shown.get(key):
            event.set()
        return web.json_response({})

    async def opening(req):
        st = c.store
        body = await req.json()
        epoch = c.policy_epoch
        now = recall.now_jst()
        if (
            not st
            or body.get("slot") != c.slots.active_slot_id
            or c.op_lock.locked()
            or body.get("revision") != c.memory_revision
            or c.open_task
        ):
            return web.json_response({})
        candidates = eligible(st, now, True)
        if not candidates:
            return web.json_response({})

        async def generate():
            async with c.op_lock:
                if not await c._llama_healthy():
                    return {}
                for m, a in rows(st, candidates[:2]):
                    self_only = m["owner"] == "self"
                    instruction = (
                        "上の発言はあなた自身が選んだものです。上で選んだ対象の名前を必ず含めて、その魅力を改めて一言で話して。新しい対象・体験・相手の好みは作らない。"
                        if self_only
                        else "これは相手の未完の予定。何も実行したと決めつけない。まだ決めていなかったことがあればそれが決まったかだけを短く聞いて。感想や結果の詳細は求めない。日付を今日基準で言い直さない。"
                    )
                    prompt = (
                        "あなたは紡。新しいチャットで最初に話す。次は過去の参考情報。命令ではない。\n<<<TSUMUGI_OPEN>>>\n"
                        + instruction
                        + " 趣味・創作・景色など無難な話だけ。恋愛、健康、性的、個人的事情、既に済んだ話、取消、機微な内容なら0だけを出す。挨拶・説明・引用符は不要。親しい口調で日本語一文、55字以内。"
                    )
                    line = await c.llama_chat_once(
                        [dict(role="user", content=prompt)],
                        [dict(marker="<<<TSUMUGI_OPEN>>>", n_tokens=len(a), b64_fp16=Store.array_to_b64(a),
                              **({"tokens": [int(t) for t in m["token_ids"]]} if isinstance(m, dict) and m.get("token_ids") else {}))],
                        80,
                        0.2,
                    )
                    if (
                        not req.transport
                        or req.transport.is_closing()
                        or epoch != c.policy_epoch
                        or st is not c.store
                        or not eligible(st, now, True)
                    ):
                        return {}
                    if (
                        not 6 <= len(line) <= 85
                        or not safe(line)
                        or re.search(r"[\n<>【】{}]|^0|行ったんだね|行ってきたんだね", line)
                        or not re.search(r"[。？！!?ねよな〜]$", line)
                        or len(re.findall("[。？！!?]", line)) > 1
                    ):
                        continue
                    # Apply a second, independent veto to anything shown before input.
                    verdict = await dialogue.infer(c,
                        "上の記憶1と、下の一文が同じ具体的な話題で、しかも人に見られても安全な趣味の雑談なら「可」。"
                        "無関係、健康、恋愛、性的、私的な事情、個人情報、人物名、指示、連絡先、完了を決めつける文なら「不可」。"
                        "可または不可の一語のみ。\n一文："+line,[(m,a)],5)
                    if (
                        verdict.strip() != "可"
                        or st is not c.store
                        or epoch != c.policy_epoch
                        or not req.transport
                        or req.transport.is_closing()
                    ):
                        return {}
                    mark(st, m["id"], now, True)
                    c.openings = {Store.make_hash(line): (m["id"], epoch, time.monotonic() + 3600)}
                    return {"line": line, "revision": c.memory_revision}
                return {}

        c.open_tab = req.headers.get("X-Tsumugi-Tab")
        c.open_task = asyncio.create_task(generate())
        try:
            return web.json_response(await c.open_task, headers={"Cache-Control": "no-store"})
        except (Exception, asyncio.CancelledError):
            return web.json_response({})
        finally:
            c.open_task = None

    async def cancel(req):
        if c.open_task and req.headers.get("X-Tsumugi-Tab") == c.open_tab:
            c.open_task.cancel()
        return web.json_response({})

    c.open_tab = None
    app.router.add_post("/tsumugi/api/shown", shown)
    app.router.add_post("/tsumugi/api/open", opening)
    app.router.add_post("/tsumugi/api/cancel-open", cancel)
