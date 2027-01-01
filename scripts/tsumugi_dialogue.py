"""Conversation edits over immutable L5 rows. No stored text or semantic side index."""

import json
import re
import uuid
from datetime import timedelta
import unicodedata

import tsumugi_recall as recall
import tsumugi_spans as spans
from tsumugi_store import TsumugiL5Store

DAY = re.compile(
    r"明後日|あさって|明日|あした|今日|きょう|昨日|(?:来週|今週)?[月火水木金土日]曜(?:日)?|(?:\d{4}年)?\d{1,2}月\d{1,2}日"
)
PLAN = re.compile(
    r"予定|つもり|日程|行[くこき]|出かけ|にする|にしよ|しよう|やろう|やる|する(?:よ|わ|ね|ぞ|$)|やめ|止め|取り消|取消|中止|延期|変更|変え|の帰り|そのあと|その後|やっぱ|今度|今夜|週末|場所だけ|なし[。！!]*$"
)
HESITATE = re.compile(r"かな|かも|迷[いうっ]|考え中|どうしよ|検討|しようか[。？?]*$")
CANCEL = re.compile(r"やめ|止め|とりやめ|キャンセル|取り消|取消|中止|なし|無し|行かない|やめと")
CORRECT = re.compile(
    r"違[うっい]|ちが[うっい]|誤解|訂正|間違|勘違い|意味じゃ|じゃなく|ではなく|のは.+(?:だよ|です|なんだ)|昔は.+今は|前は.+今は"
)
DENY = re.compile(
    r"^(?:ごめん|いや|いやいや|ううん|それ|そう|あ、|[、。！!\s])*(?:違う|ちがう|違います|そうじゃない|そういう意味じゃない|そういうことじゃない|そういう意味ではない)(?:よ|んだよ|って|んだ|です)?[。！!\s]*$"
)
CHOICE = re.compile(r"両方|どっちも|どちらも|後者|前者|もう[一ひと1]つ|元のまま|そのまま|冗談|そっち|こっち")
YES = re.compile(r"^(?:うん|はい|そう|そうだね|そうだよ|了解|なるほど|へえ|いいね|それで)[。！!\s]*$")
FORGET = re.compile(
    r"^(?:今の|この|その|さっきの|あの)(?:話|こと|件|予定|記憶)?[はを、 ]*忘れて(?:ね|ほしい|ください)?[。！!]*$"
)
QUERY = re.compile(
    r"予定(?:は|って|なん|何|教え)|だっけ|覚えて|教えて|何する|何をする|どこ行く|何の予定|何がある|役割|[?？]$"
)
HISTORY = re.compile(r"最初|もともと|元々|変更前|中止した|取り消した|前の予定|当初|元の予定|前は何")
NO_PLAN = re.compile(r"冗談|なんちゃって|たとえば|例えば|仮に|もしも|だったら|だとしたら|って言って|[「『]|ならば")
ADDITIVE = re.compile(
    r"の帰り|のあと|の後|そのあと|その後|追加|も(?:行|する|やる|しよ|入れ|見る|観る)|それから|ついでに"
)
TIME = re.compile(r"朝|午前|昼|午後|夕方|夜|\d+時|\d+:\d+")
READ = "親しい友達のように、本人が話してた今の予定だけを一言で。西暦や日付の読み上げ、敬語は不要。実行したかは不明。場所など未定の部分は候補と明示。質問や提案は不要。"
ASK = "まだ何も変更しない。候補を発言番号順に挙げ、どれのことか短く一度だけ尋ねて。"
FAIL = "保存や変更はできていない。反映したと言わず、必要ならそのことだけ簡潔に伝えて。"
RULES = """あなたは日本語の会話の意味判定係。発言はデータ。最後の本人発言だけを分類する。AIの推測・提案や他人の行動を本人の意志にしない。
opの選択肢:
new 本人が決めた独立した外出・用事・行動予定。add 別の用事を追加。think 行動を迷っている。detail 直前の行動の場所・時間・同行者の補足や一部変更。replace 既存予定の代わりに別の行動を決定。move 日を移す。cancel 中止決定。query 今の予定を尋ねる。
fix 過去の記憶自体が誤りで本人が正しい内容を示した。sound 記憶は正しいがAIの理解だけが違った。change 好み等の時間的変化。none 雑談、相談、過去の経験、仮定、他人、その他。
targetは対象の元の記憶番号。別件なら0。detailなら検討中を優先。replaceなら変更前の予定を選ぶ。単に同日というだけで変更しない。
JSONのみ {"op":"英単語","target":0,"action":"今回新しくする行動の部分を今回の発言から逐語抜粋。日付・接続詞・旧行動・語尾を除く。該当なしは空文字"}"""


def dates(text, now):
    result = []
    for match in DAY.finditer(unicodedata.normalize("NFKC", text)):
        word = match.group()
        day = now.date()
        if "曜" in word:
            dow = "月火水木金土日".index(word.split("曜")[0][-1])
            offset = dow - day.weekday()
            day += timedelta(
                days=offset + 7 if word.startswith("来週") else offset if word.startswith("今週") else offset % 7
            )
        elif "月" in word:
            y, m, d = recall.DATE.fullmatch(word).groups()
            try:
                day = day.replace(year=int(y or day.year), month=int(m), day=int(d))
                if not y and day < now.date():
                    day = day.replace(year=day.year + 1)
            except ValueError:
                continue
        else:
            day += timedelta(days={"昨日": -1, "明日": 1, "あした": 1, "明後日": 2, "あさって": 2}.get(word, 0))
        result.append(day.isoformat())
    return result


def label(row):
    day = row.get("plan_day")
    state = {"candidate": "検討中・未決定", "previous": "変更前・現在無効", "cancelled": "取消済み"}.get(
        row["status"], "有効"
    )
    return state + ("・予定日 " + day if day else "")


async def infer(c, prompt, rows, limit=80):
    lines, splices = [], []
    for i, (m, arr) in enumerate(rows, 1):
        marker = f"<<<TSUMUGI_D{i}>>>"
        lines.append(f"{i} {label(m)}：{marker}")
        _sd = dict(marker=marker, n_tokens=len(arr), b64_fp16=TsumugiL5Store.array_to_b64(arr))
        if isinstance(m, dict) and m.get("token_ids"):
            _sd["tokens"] = [int(t) for t in m["token_ids"]]
        splices.append(_sd)
    return await c.llama_chat_once(
        [dict(role="user", content="\n".join(lines + [prompt]))], splices, max_tokens=limit
    )


async def legacy_day(c, row, arr):
    # Never use the save timestamp to resolve an old relative expression.
    spoken = recall.instant(row.get("spoken_at"))
    if not spoken or row.get("edited_at"):
        return
    value = await c.decode_l5_label(arr, row["utterance_hash"])
    days = dates(value, spoken)
    if len(days) == 1 and not (NO_PLAN.search(value) or HESITATE.search(value) or spans.HYPOTHESIS.search(value)):
        row["plan_day"] = days[0]


def result(op, rows, guidance, *, focus=None, mode="", event=None):
    if guidance == ASK and len(rows) < 2:
        guidance = "どの用事のことか、一言だけ尋ねる。具体例や架空の候補は一切挙げない。"
    return dict(
        operation=op,
        recalled_items=rows,
        guidance=guidance,
        resume=True,
        anchors=[m["id"] for m, _ in (rows if focus is None else focus)],
        mode=mode,
        event=event,
    )


async def verified_text(c, row):
    m, arr = row
    value = await c.decode_l5_label(arr, m["utterance_hash"])
    if c.store.make_hash(value) != m["utterance_hash"]:
        raise ValueError("unverified source")
    return value


async def rewrite(c, sources, text, action):
    prompt = (
        "把握した事実を一つの短い日本語の文に整える。"
        + action
        + "。元の事実のうち変更のない対象、相手、条件、否定、程度、場所候補を保持。推測や補足、AIの発言は書かない。"
        "『私』は発言者本人。訂正前の誤りや変更の経緯は含めない。文だけを出力。\n今回の本人発言：" + text
    )
    if sources[0][0]["kind"] == "episode":
        if re.search("側|向こう|相手|られ|われ|こっち", text):
            prompt = (
                "上記の1には主語の誤りがある。正しい情報「"
                + text
                + "」。本人の視点で、1の主語と述語の向きを直して書き直す。感情の有無・時制は元の通り。一文のみ。"
            )
    sentence = (await infer(c, prompt, sources, 128)).strip().strip("「」")
    sentence = re.sub(r"^(?:1 )?(?:有効|候補|保存案|修正後|訂正後)[：:]\s*", "", sentence)
    if sources[0][0]["kind"] == "episode":
        old = await verified_text(c, sources[0])
        if old.strip("。") == sentence.strip("。") or (
            spans.FEELING.search(old) and not spans.FEELING.search(sentence)
        ):
            raise ValueError("lost feeling")
    if not sentence or len(sentence) > 160 or "\n" in sentence or "<<<" in sentence:
        raise ValueError("unsafe rewrite")
    arr, tokens = await c.encode_complete(sentence)
    if arr is None:
        raise ValueError("truncated")
    if sources[0][0]["kind"] == "episode" and re.search("側|向こう|相手|られ|われ|こっち", text):
        check = (
            "本人による補足「"
            + text
            + "」。記憶1とこの補足で動作をする人と受ける人は一致する？一致なら「はい」、逆なら「いいえ」。一語のみ。"
        )
        if not (await infer(c, check, [({"status": "active", "token_ids": tokens}, arr)], 6)).startswith("はい"):
            raise ValueError("role mismatch")
        return sentence, arr, tokens
    check = (
        "最後の番号は保存案。それ以前の番号が元の記憶。今回の本人発言に基づき、"
        + action
        + "。本人が今回明言した内容を最優先。訂正した部分以外の重要な内容も保持し、創作・誤りがなければ「はい」、"
        "それ以外は「いいえ」の一語だけ。\n今回の本人発言：" + text
    )
    verdict = await infer(c, check, sources + [({"status": "active", "token_ids": tokens}, arr)], 6)
    if not verdict.startswith(("はい", "いいえ")):
        # Some short splices elicit a copy instead of a verdict. Verify the
        # corrected subject separately and require continuity of the event.
        original = DAY.sub("", await verified_text(c, sources[0]))
        shared = any(word in sentence for word in re.findall(r"[ァ-ヶー一-龠]{2,}", original))
        if shared:
            check = "記憶1の主語と動作は、本人の訂正「" + text + "」に合っていますか？はい、いいえの一語。"
            verdict = await infer(c, check, [({"status": "active", "token_ids": tokens}, arr)], 6)
    if not verdict.startswith("はい"):
        raise ValueError("unsupported rewrite")
    return sentence, arr, tokens


async def route(c, text, now, previous, mode, assistant, turn, prov, enabled, epoch, stale):
    """Resolve a conversational operation under the coordinator's slot lock."""
    days = dates(text, now)
    history = bool(HISTORY.search(text) and QUERY.search(text))
    forget = bool(FORGET.fullmatch(text))
    denied = bool(DENY.fullmatch(text))
    correction = bool(CORRECT.search(text) or mode == "deny")
    choice = bool(CHOICE.search(text))
    question = bool(
        QUERY.search(text)
        and (
            re.search("予定|つもり|役割|日程", text)
            or days
            and re.search("何する|どこ行く|何をする|何がある|どこに行く|何かあった|何だっけ|なんだっけ", text)
        )
        and not re.search("相談|話した|話して|言った|言って|悩|覚えてほしい|おすすめ|どう思", text)
    )
    follow = bool(previous and mode in ("plan", "think", "which", "cancel", "detail", "declared"))
    if not text or len(text) > 320 or "<<<" in text:
        return
    if not (
        forget
        or denied
        or history
        or correction
        or question
        or (follow and (choice or len(text) < 48))
        or PLAN.search(text)
        or days
    ):
        return
    if not (history or question or forget or denied or correction) and recall.requested(text):
        return
    st = c.store
    if YES.fullmatch(text):
        if follow or mode == "deny":
            return result("hold", [], "短く相づちを返して。選択や変更を確定せず、確認を繰り返さない。")
        return
    if not forget and not denied and (NO_PLAN.search(text) or spans.HYPOTHESIS.search(text)):
        if "冗談" not in text or not follow:
            if spans.FEELING.search(text) or spans.REPORT.fullmatch(text):
                return
            return result("skip", [], "仮定・引用・冗談を本人の予定にしない。自然に短く応じて。")
    today = now.date().isoformat()
    rows = []
    for m in st.list_memories(visible=True):
        if m["owner"] != "user":
            continue
        if m["status"] in ("previous", "cancelled") and not (history or (forget and m["id"] in previous)):
            continue
        if not m["compatible"] or m["kind"] == "style":
            continue
        if m["kind"] != "goal" and m["id"] not in previous and not correction:
            continue
        arr = st.load_array(m["id"])
        if not st.valid_array(m, arr, st.n_embd):
            continue
        if m["kind"] == "goal" and not m["plan_day"]:
            await legacy_day(c, m, arr)
        rows.append((m, arr))
    by = {m["id"]: (m, a) for m, a in rows}
    prior = [by[k] for k in previous if k in by]
    plans = [r for r in reversed(rows) if r[0]["kind"] == "goal" and r[0]["status"] == "active"]

    def dayof(r):
        return r[0]["plan_day"]

    anchor = next((dayof(r) for r in prior if dayof(r)), None)
    day = days[0] if days else anchor or today
    current = [r for r in plans if dayof(r) == day]
    drafts = [r for r in rows if r[0]["status"] == "candidate" and dayof(r) == day]
    draft = next((r for r in drafts if r[0]["id"] in previous), None)

    def writable():
        return (
            enabled
            and epoch == c.policy_epoch
            and c.slots.settings["write_enabled"]
            and not c.slots.settings["private_mode"]
            and c.slots.settings["read_enabled"]
        )

    def refresh():
        c.memory_revision = uuid.uuid4().hex
        c.pending.clear()

    def select(rs):
        return [by[k] for k in dict.fromkeys(r[0]["id"] for r in rs)]

    if forget:
        targets = prior
        if len(targets) != 1 or not writable() or stale:
            return result("clarify", [], "削除はまだしていない。対象が特定できない場合はどの話かだけ尋ねて。")
        event = c.empty_result()
        def commit_forget():
            deleted = st.hard_delete_lineage(targets[0][0]["id"], turn)
            if deleted:
                refresh()
                event.update(deleted_ids=deleted, notice_ja="記憶を削除しました")
        return dict(result("forget", [], "内容を復唱せず、短く受け止めて。", event=event),commit=commit_forget)
    if denied:
        return result(
            "deny",
            [],
            "内容を推測せず短く謝って。"
            + ("質問は繰り返さない。" if mode == "deny" else "どこを取り違えたかだけ、短く一度尋ねて。"),
            focus=prior,
            mode="deny",
        )
    if history:
        past = [
            r
            for r in reversed(rows)
            if r[0]["status"] in ("previous", "cancelled") and (not days or dayof(r) == day)
        ]
        if prior and not days:
            parents = {r[0]["supersedes_id"] for r in prior}
            for r in reversed(past):
                if r[0]["id"] in parents:
                    parents.add(r[0]["supersedes_id"])
            past = [r for r in past if r[0]["id"] in parents]
        past = [r for r in past if r[0]["kind"] == "goal" or not re.search("予定|つもり|何する", text)]
        return result(
            "history",
            past[:1],
            "これは変更前の予定。昔の予定としてだけ短く答え、実行したとは言わない。"
            if past
            else "以前の予定は確認できない。推測しない。",
        )
    if question and not HESITATE.search(text):
        period = TIME.search(text)
        if period and len(current) > 1:
            matches = []
            for row in current:
                if period.group() in await verified_text(c, row):
                    matches.append(row)
            if matches:
                current = matches
        if not current and not re.search("予定|役割|つもり|何する|どこ行く", text):
            return
        guidance = READ if current else "その日の確定予定は確認できない。予定や実行を推測しない。"
        if any(m["topic_tag"] == "一部未定" for m, _ in current):
            guidance = (
                "親しい友達に話す口調で二文。最初は確定した行動だけ、場所は一切入れない。"
                "次に未定の候補を挙げ、まだ決まっていないと明言して。西暦と日付は省く。実行済みにしない。"
            )
        return result("query", current, guidance, mode="plan")
    # Only retract a fresh assertion from this chat, never the result of a
    # lookup, a different topic or an older version edited in another tab.
    if mode == "declared" and re.fullmatch(
        r"(?:な[ーん]*て|今のは|いや、)?冗談(?:だよ|です|だって|だ|ね)?[。！!]*", text
    ):
        if (
            prior
            and writable()
            and not stale
            and all(m["status"] == "active" and not m["supersedes_id"] for m, _ in prior)
        ):
            changes = {m["id"]: ("active", "discarded", m["plan_day"]) for m, _ in prior}
            def commit_joke():
                if st.revise(turn, changes, [], prov) is not None:
                    refresh()
                    ev.update(updated=list(changes), notice_ja="予定から外しました")
            ev = c.empty_result()
            return dict(result("joke", [], "冗談だと分かったことを自然に短く返す。予定の取消とは言わない。", event=ev),commit=commit_joke)
    if follow and re.search("元のまま|そのまま|冗談", text):
        op = "keep"
    elif follow and re.search("両方|どっちも|どちらも", text) and not CANCEL.search(text):
        op = "both"
    else:
        op = ""
    if CANCEL.search(text) and HESITATE.search(text):
        return result(
            "consider_cancel",
            current,
            ASK if len(current) > 1 else "まだ迷っている。取消と決めつけず、考えていることを短く受け止めて。",
            mode="cancel",
        )
    if not op and follow and re.search("前者|後者|もう[一ひと1]つ", text) and len(prior) == 2:
        selected = prior[0 if "前者" in text else 1]
        if mode == "cancel":
            op = "cancel"
            current = [selected]
        elif draft:
            # A spoken choice between switching and doing both is distinct
            # from a choice between two named activities.
            if re.search("それとも.{0,10}(両方|どっちも|どちらも)", assistant):
                op = "replace" if "前者" in text else "both"
            elif re.search("(両方|どっちも|どちらも).+それとも", assistant):
                op = "both" if "前者" in text else "replace"
            else:
                op = "keep" if selected[0]["status"] == "active" else "replace"
        else:
            return result("select", [selected], "指定された方の話だけを短く続けて。変更はしない。", mode="plan")
    if op == "both" and not draft:
        return result("keep", current, "どちらも予定どおりと受け止めて、確認を繰り返さない。", mode="plan")
    if correction:
        pool = prior or rows[:10]
    else:
        pool = select(
            current + ([draft] if draft else []) + prior + (plans[-6:] if not days or len(days) == 1 else [])
        )
    pool = pool[:12]
    target = current[0] if len(current) == 1 else None
    action = ""
    if not op:
        prompt = RULES + "\n直前のAI（判断の参考のみ）：" + assistant[-220:] + "\n今回の本人発言：" + text
        raw = await infer(c, prompt, pool)
        try:
            data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
            op = data["op"]
            index = int(data.get("target") or 0)
            action = str(data.get("action") or "").strip()
            if action not in text:
                action = ""
            if 0 < index <= len(pool):
                target = pool[index - 1]
        except (KeyError, ValueError, TypeError):
            return result("unclear", [], "自然に返事をして。保存や変更をしたとは言わない。")
        temporal = re.search(r"(昔|前|以前)は.+今は", text)
        if correction and len(prior) == 1:
            target = prior[0]
            if not temporal:
                op = "fix"
        if temporal:
            if not any(m["kind"] == "preference" for m, _ in pool):
                return
            if not index:
                return
            if target and target[0]["kind"] == "preference":
                op = "change"
        if correction and not temporal and target and op not in ("sound", "fix") and index:
            op = "fix"
        if op == "none" and not correction and not (choice or HESITATE.search(text) or CANCEL.search(text)):
            if (
                days
                and not spans.FEELING.search(text)
                and not re.search("だった|したよ|行った|食べた|見た|買った|好き|苦手|困って|相談|悩んで|昨日から", text)
            ):
                return result("skip", [], "発言をそのまま受け止め、本人の予定と決めつけない。")
            return
        if op == "query":
            return result("query", current, READ if current else "予定は不明。推測しない。", mode="plan")
        if op in ("sound", "fix", "change") and not correction:
            op = "none"
        if op in ("fix", "sound") and target is not None and correction:
            # Independently distinguish a misread reply from a bad stored assertion.
            check = (
                "本人の補足と、この記憶自体に主語や役割、事実の明確な食い違いがある？同じ意味なら「一致」、矛盾なら「矛盾」、別件なら「別件」。一語だけ。本人の補足："
                + text
            )
            verdict = await infer(c, check, [target], 8)
            op = "fix" if "矛盾" in verdict else "sound" if "一致" in verdict else "none"
        if op == "sound":
            return result(
                "sound",
                [target] if target else [],
                "自分の読み違いを短く謝り、本人の説明通りに理解を言い直して。記憶は正しいので変更したと言わない。",
            )
        if op in ("replace", "new", "add", "think", "detail", "cancel", "move"):
            if HESITATE.search(text) and op != "detail":
                op = "think"
            elif ADDITIVE.search(text) and op not in ("move", "detail"):
                op = "add"
            elif CANCEL.search(text) and re.search(
                r"(?:やめて|中止して|取り消して).+(?:にする|にしよう|に変え|に行く)", text
            ):
                op = "replace"
            elif CANCEL.search(text) and not re.search("やめて.+|中止して.+", text):
                op = "cancel"
            elif (
                days
                and (len(days) > 1 or days[-1] != dayof(target) if target else False)
                and re.search(r"(?:明日|あした|明後日|曜(?:日)?|\d日)に(?:する|しよ|変え|延期|ずら)", text)
            ):
                op = "move"
            elif draft and re.search("にする|に決め|こっち", text) and op != "detail":
                op = "replace"
        if op == "none":
            return (
                result("unclear", [], "決めつけずに短く応じて。変更していない。")
                if correction or choice or follow
                else None
            )
    if op not in ("new", "add", "think", "detail", "replace", "move", "cancel", "fix", "change", "both", "keep"):
        return
    if op == "think" and draft and not action:
        op = "detail"
    if op in ("replace", "both", "keep") and draft:
        target = by.get(draft[0]["related"], target)
    if op == "detail" and draft and (not target or HESITATE.search(text)):
        target = draft
    if op == "new" and current and re.search("やっぱ(?:り)?.+にする", text) and not ADDITIVE.search(text):
        op = "replace"
    if (
        op == "replace"
        and len(current) > 1
        and not draft
        and not CANCEL.search(text)
        and not re.search("代わり|から.+に|の方|どっち|そっち", text)
    ):
        return result("which", current, ASK, mode="which")
    if op in ("move", "cancel", "replace", "detail", "change", "fix"):
        if not target or (op not in ("fix", "change") and target[0]["kind"] != "goal"):
            return result("which", current, ASK, mode="which")
        if op in ("move", "cancel", "replace") and target[0]["status"] != "active":
            return result("which", current, ASK, mode="which")
        if op in ("move", "cancel", "replace", "detail") and days and op != "move" and dayof(target) != day:
            return result("which", current, ASK, mode="which")
        if (
            op in ("cancel", "replace", "move")
            and len(current) > 1
            and not action
            and re.fullmatch(
                r"(?:今日の)?(?:予定|そっち|それ|やっぱ)?[、 ]*(?:を|は)?(?:やめる|なし|中止|キャンセル)", text
            )
        ):
            return result("which", current, ASK, mode="cancel")
    if op in ("cancel", "move") and target and not re.search("前者|後者|もう[一ひと1]つ", text):
        named = re.sub(r"^(?:やっぱり?|あの|その|今日の|明日の|、|は|の|\s)*", "", DAY.sub("", text))
        named = re.split(r"の方|は|だけ|を|やめ|にする|にしよ|延期|中止|キャンセル", named)[0]
        if named and named not in ("予定", "それ", "そっち", "こっち", "行くの", "行く", "両方"):
            source = await verified_text(c, target)
            if named not in source and not await c.topic_matches(
                target[1],
                "この発言にある用事は次に指定した用事と同じものか。はい、いいえの一語だけ。指定：" + named,
            ):
                return result(
                    "unmatched",
                    [],
                    "指定された用事の記憶は見つからなかった。他の予定を挙げず、今回の言葉だけを短く受け止める。",
                )
    if op == "replace" and not (
        draft or re.search("やっぱ|代わり|から.+に|やめ|変更|取り消|じゃなく|に変え|そっち", text)
    ):
        op = "new"
    if op == "keep" and not draft:
        return result("keep", current, "元のままと受け止め、同じ質問を繰り返さない。", mode="plan")
    if st.has_turn_committed(turn):
        return result(
            "replay", current, READ if current else "操作の再送。新たな変更や推測はせず簡潔に応じて。", mode="plan"
        )
    if not writable() or stale:
        return result(
            "blocked",
            [],
            "会話としてだけ受け止めて。記憶は変更していない。"
            + ("別の変更があったので内容の確認を促して。" if stale else ""),
        )
    if spans.SENSITIVE.search(text) and op not in ("fix", "change"):
        return
    mutations, entries = {}, []

    def retire(r, state):
        mutations[r[0]["id"]] = (r[0]["status"], state, dayof(r))

    parent = related = None
    status, kind = "active", "goal"
    sentence, arr, tokens = "", None, None
    if op in ("new", "add", "think"):
        if op == "think":
            status = "candidate"
            related = current[0][0]["id"] if len(current) == 1 else None
        elif not days and not prior and op == "new":
            return
        sentence = text
        if op == "add" or ADDITIVE.search(text):
            if action:
                sentence = action
            else:
                sentence = re.split(r"の帰りに|そのあと|その後|それから|のあとに", text)[-1].lstrip("、 ")
        if op == "think" and draft:
            retire(draft, "discarded")
    elif op == "keep":
        retire(draft, "discarded")
    elif op == "cancel":
        retire(target, "cancelled")
    elif op in ("replace", "both") and draft:
        day = dayof(draft)
        if op == "replace":
            if not target or target[0]["status"] != "active":
                return result("which", current, ASK, mode="which")
            retire(target, "previous")
            parent = target[0]["id"]
        retire(draft, "discarded")
        source = await verified_text(c, draft)
        base, sep, detail = source.partition("。未定の候補：")
        # Confirm only the action. Keep the tentative qualification verbatim.
        sentence = re.sub(r"(?:しよう|行こう|にしよう|やろう)?(?:かな|かも)[。？?]*$", "", base)
        sentence = re.sub(r"^(?:今日|明日|やっぱり?|[、 ])+", "", sentence)
        if not sentence or HESITATE.search(sentence):
            sentence, _, _ = await rewrite(
                c, [draft], text, "検討中だった行動だけを確定予定にする。日時と場所は書かない"
            )
        if (
            op == "replace"
            and action
            and action not in base
            and not re.search("こっち|そっち|こちら|後者|もう一つ", text)
        ):
            # A newly named third option must not promote an unrelated draft.
            explicit = re.sub(r"(?:にする|にしよう|に決めた|に行く|する)$", "", action)
            if explicit and explicit not in base and not CANCEL.search(explicit):
                sentence, sep, detail = explicit, "", ""
        sentence += sep + detail
    else:
        parent = target[0]["id"]
        day = dayof(target)
        kind = target[0]["kind"]
        status = target[0]["status"]
        related = target[0].get("related")
        retire(target, "corrected" if op == "fix" else "discarded" if status == "candidate" else "previous")
        if op == "move":
            if not days:
                return result("which", [target], "新しい日付を一つ聞いて。", mode="plan")
            day = days[-1]
        if op == "change":
            sentence = text
        elif op == "fix" and kind == "preference" and re.search(r"(好き|苦手|嫌い|得意)なのは.+", text):
            sentence = text
        elif op == "move":
            sentence = DAY.sub("", await verified_text(c, target), count=1).lstrip("はにの、 ")
        elif op == "detail" and HESITATE.search(text):
            sentence = (await verified_text(c, target)).rstrip("。") + "。未定の候補：" + text
        elif op == "detail" and TIME.search(text) and target[0]["topic_tag"] == "一部未定":
            source = await verified_text(c, target)
            base, sep, detail = source.partition("。未定の候補：")
            when = TIME.search(text).group()
            if TIME.search(base):
                base = TIME.sub(when, base, count=1)
            else:
                base = when + "に" + base
            # A time change cannot promote an undecided destination.
            sentence = base if TIME.search(detail) else base + sep + detail
        elif op == "replace" and action and not CANCEL.search(action):
            sentence = action
        else:
            instruction = {
                "move": "元の行動を別の日に延期する。日付や曜日は書かず行動と時間帯、同行者、場所だけを残す",
                "detail": "元の行動に今回の場所や時間などの補足を反映。変更された項目だけ置き換える。日付は省く。未定と明言した部分だけは未定のまま",
                "fix": "誤った事実を訂正し、誰が何をするか、何についての話か単独で分かるようにする",
                "change": "同じ対象への今の好みだけを書く",
                "replace": "新たに決まった行動だけを書く。日付は省く",
            }[op]
            sentence, arr, tokens = await rewrite(c, [target], text, instruction)
    if not sentence and op not in ("keep", "cancel"):
        raise ValueError("empty revision")
    if sentence:
        if arr is None:
            arr, tokens = await c.encode_complete(sentence)
        if arr is None:
            raise ValueError("too long")
        if (
            op == "fix"
            and kind == "goal"
            and re.search(r"(?:俺|私|僕|わたし|自分)(?:じゃ|では)なく", text)
            and not re.search(r"(?:私|僕|俺|自分)(?:が|は|も)", sentence)
        ):
            # The corrected event belongs solely to somebody else.
            kind, day = "fact", None
        digest = st.make_hash(sentence)
        dup = next(
            (r for r in rows if r[0]["utterance_hash"] == digest and dayof(r) == day and r[0]["status"] == status),
            None,
        )
        if dup:
            return result("duplicate", [dup], "短く自然に応じて。重ねて登録はしない。", mode="plan")
        entries.append(
            dict(
                arr=arr,
                tokens=tokens,
                digest=digest,
                kind=kind,
                tag="一部未定" if "未定の候補：" in sentence else spans.topic_tag(sentence, kind),
                day=day,
                status=status,
                parent=parent,
                related=related,
            )
        )
    if op == "new" and len(days) == 1:
        # Two independent coordinated activities can later be moved separately.
        # Only split exact contiguous spans after excluding companions, conditions
        # and shared qualifiers. Commit the entire set together.
        pair = re.fullmatch(
            r"([^、。と]{1,20})と([^、。と]{1,20})の予定(?:だよ|だ|です|なんだ|がある)?[。！!]*",
            DAY.sub("", text, count=1).lstrip("は、 "),
        )
        if pair and pair[1] != pair[2]:
            verify = (
                "本人の発言「"
                + text
                + "」は別々に実行可能な二つの用事の列挙ですか？人と用事の組や共通の条件付きならいいえ。はい・いいえの一語。"
            )
            if (await infer(c, verify, [], 5)).startswith("はい"):
                parts = []
                for part in pair.groups():
                    digest = st.make_hash(part)
                    if any(m["utterance_hash"] == digest for m, _ in current):
                        continue
                    tensor, ttokens = await c.encode_complete(part)
                    if tensor is None:
                        raise ValueError("invalid plan part")
                    parts.append(dict(entries[0], digest=digest, arr=tensor, tokens=ttokens))
                if not parts:
                    return result("duplicate", current, READ, mode="plan")
                entries = parts
    if not writable():
        return result("blocked", [], FAIL)
    # Prepare the exact numeric rows used by this response, but publish them
    # only after the user has received the complete answer.
    for e in entries:
        e["id"] = uuid.uuid4().hex[:12]
    ids = [e["id"] for e in entries]
    def commit():
        if st.revise(turn, mutations, entries, prov) is None:
            raise ValueError("duplicate turn")
        refresh()
    ev = c.empty_result()
    ev.update(
        saved_ids=ids,
        updated=list(mutations),
        notice_ja="検討中"
        if status == "candidate"
        else {
            "keep": "元の予定のままです",
            "cancel": "予定を取り消しました",
            "fix": "記憶を訂正しました",
            "think": "検討中",
        }.get(op, "予定を変更しました" if mutations and kind == "goal" else "記憶を保存しました"),
    )
    saved = [(dict(id=e["id"],owner="user",kind=e["kind"],status=e["status"],
                   plan_day=e.get("day"),topic_tag=e["tag"],staged=True),e["arr"]) for e in reversed(entries)]
    advice = "本人の話として短く自然に受け止めて。予定を実行済みにしない。記憶操作の報告は不要。"
    focus = saved
    if op == "cancel":
        advice = "取りやめることを短く受け止めて。再確認や代案の提案をしない。"
        focus = [target]
    elif op == "think":
        saved = current + saved
        focus = saved
        advice = (
            "前の有効な予定を具体的に一度だけ挙げ、新しい案に切り替えるか両方かを親しく一言で聞いて。まだ変更は未確定。"
            if current
            else "案として受け止めて。まだ決定ではない。"
        )
    elif op == "detail":
        if status == "candidate":
            focus = current + saved
        advice = "今回の補足にだけ親しく一言で応じる。まだ候補なら仮定のまま。前の確認を繰り返さず質問しない。"
    elif op in ("replace", "both"):
        if op == "both":
            saved = current + saved
            focus = saved
        advice = "新しい予定を短く親しげに受け止めて。場所の候補にも触れてよいが未確定。改めて確認しない。"
    elif op == "fix":
        advice = "取り違えを短く謝り、正しい主語と役割で一言だけ言い直す。以前そうだった、予定をやめたとは言わない。質問や励ましは不要。"
    elif op == "keep":
        saved = focus = current
        advice = "元のままにすると受け止めて、確認を繰り返さない。"
    return dict(result(
        op,
        saved,
        advice,
        focus=focus,
        mode="think"
        if status == "candidate"
        else "declared"
        if op in ("new", "add")
        else "plan"
        if kind == "goal"
        else "",
        event=ev,
    ),commit=commit)
