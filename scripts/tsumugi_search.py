#!/usr/bin/env python3
"""TSUMUGI web search backend (no API key).

Primary: Yahoo! JAPAN web search HTML (verified reachable & parseable from
this PC on 2026-12-28; DuckDuckGo html endpoint returns a bot wall and
Brave returns 429 from this network).
Fallback: Bing HTML (b_algo blocks, redirect URLs unwrapped).

Returns a list of {"title", "url", "snippet"} dicts. Optionally fetches a
short plain-text excerpt of the top pages. All network errors are swallowed
and reported as an empty list so a search failure never breaks a chat turn.

PRIVACY: the query string is sent to the external search engine
(search.yahoo.co.jp / www.bing.com). This is only invoked when the user
has explicitly enabled the ネット検索 toggle in the TSUMUGI panel.
"""
import asyncio
import json
from dataclasses import dataclass
import unicodedata
import html as html_mod
import re
import urllib.parse

import aiohttp

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
_HEADERS = {"User-Agent": _UA, "Accept-Language": "ja-JP,ja;q=0.9"}


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html_mod.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


async def _get(session: aiohttp.ClientSession, url: str, timeout: float) -> str:
    async with session.get(url, headers=_HEADERS,
                           timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
        if resp.status != 200:
            return ""
        return await resp.text(errors="ignore")


def _parse_yahoo(page: str, limit: int):
    out = []
    pat = re.compile(
        r'href="(https?://[^"]+)"[^>]*class="[^"]*sw-Card__title[^"]*"[^>]*>(.*?)</a>',
        re.S)
    matches = list(pat.finditer(page))
    for i, m in enumerate(matches):
        url = html_mod.unescape(m.group(1))
        title = _clean(m.group(2))
        if not title or "search.yahoo" in url:
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else m.end() + 4000
        seg = page[m.end():min(end, m.end() + 4000)]
        snippet = _clean(seg)
        if snippet.startswith(title):
            snippet = snippet[len(title):].lstrip(" ・-|")
        out.append({"title": title[:120], "url": url, "snippet": snippet[:220]})
        if len(out) >= limit:
            break
    return out


def _parse_bing(page: str, limit: int):
    out = []
    for block in re.findall(r'<li class="b_algo".*?</li>', page, re.S):
        m = re.search(r'<h2><a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        url = html_mod.unescape(m.group(1))
        um = re.search(r"[?&]u=a1([^&]+)", url)
        if um:
            import base64
            try:
                pad = "=" * (-len(um.group(1)) % 4)
                url = base64.urlsafe_b64decode(um.group(1) + pad).decode("utf-8", "ignore") or url
            except Exception:
                pass
        title = _clean(m.group(2))
        pm = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
        snippet = _clean(pm.group(1)) if pm else ""
        if title:
            out.append({"title": title[:120], "url": url, "snippet": snippet[:220]})
        if len(out) >= limit:
            break
    return out


@dataclass
class SearchBudget:
    remaining: int
    yahoo_limited: bool = False
    bing_limited: bool = False

    async def get(self, session, engine, url, timeout):
        flag = engine + "_limited"
        if self.remaining <= 0 or getattr(self, flag):
            return ""
        self.remaining -= 1
        async with session.get(url, headers=_HEADERS, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status == 429:
                setattr(self, flag, True)
            if resp.status != 200:
                return ""
            return await resp.text(errors="ignore")


def _parse_news(page, limit):
    """Use direct article links from Bing News RSS, never the tracking URL."""
    import xml.etree.ElementTree as ET
    out = []
    try:
        root = ET.fromstring(page)
    except ET.ParseError:
        return []
    for item in root.findall("./channel/item"):
        link = item.findtext("link") or ""
        parsed = urllib.parse.urlsplit(link)
        if parsed.hostname in ("www.bing.com", "bing.com"):
            link = urllib.parse.parse_qs(parsed.query).get("url", [""])[0]
        title = _clean(item.findtext("title"))
        if title and link.startswith(("http://", "https://")):
            out.append({"title": title[:120], "url": link, "snippet": _clean(item.findtext("description"))[:220]})
        if len(out) >= limit:
            break
    return out


async def research_search(query, budget, limit=8):
    """Paced by the caller. Count every provider call and retire throttled engines."""
    q = urllib.parse.quote(query)
    engines = [
        ("yahoo", "https://search.yahoo.co.jp/search?p=" + q, _parse_yahoo),
        ("bing", "https://www.bing.com/news/search?q=" + q + "&format=rss&mkt=ja-JP", _parse_news),
        ("bing", "https://www.bing.com/search?q=" + q + "&setlang=ja", _parse_bing),
    ]
    async with aiohttp.ClientSession() as session:
        for engine, url, parse in engines:
            try:
                page = await budget.get(session, engine, url, 6)
                results = parse(page, limit) if page else []
                if results:
                    return results
            except (ValueError, aiohttp.ClientError, asyncio.TimeoutError):
                continue
    return []


async def web_search(query: str, limit: int = 5, timeout: float = 12.0):
    """Search the web. Returns [] on any failure."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        async with aiohttp.ClientSession() as session:
            page = await _get(session, "https://search.yahoo.co.jp/search?p="
                              + urllib.parse.quote(q), timeout)
            results = _parse_yahoo(page, limit) if page else []
            if not results:
                page = await _get(session, "https://www.bing.com/search?q="
                                  + urllib.parse.quote(q) + "&setlang=ja", timeout)
                results = _parse_bing(page, limit) if page else []
            return results
    except Exception:
        return []


async def fetch_excerpt(url: str, limit: int = 1100, timeout: float = 6.0) -> str:
    """Fetch a page and return a short plain-text excerpt ('' on failure)."""
    if not url or not url.startswith("http"):
        return ""
    if re.search(r"\.(pdf|zip|jpg|jpeg|png|gif|mp4|mp3)($|\?)", url, re.I):
        return ""
    try:
        async with aiohttp.ClientSession() as session:
            page = await _get(session, url, timeout)
        if not page:
            return ""
        page = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", page)
        text = _clean(page)
        return text[:limit]
    except Exception:
        return ""


async def search_with_excerpts(query: str, limit: int = 5, excerpt_top: int = 2):
    """Search and attach a short body excerpt to the top results."""
    results = await web_search(query, limit=limit)
    if results and excerpt_top > 0:
        excerpts = await asyncio.gather(
            *(fetch_excerpt(r["url"]) for r in results[:excerpt_top]),
            return_exceptions=True)
        for r, ex in zip(results[:excerpt_top], excerpts):
            if isinstance(ex, str) and ex:
                r["excerpt"] = ex
    return results


# These checks govern eligibility and evidence only. The outgoing query is
# always a whole string from the local model, including its spelling.
_ADULT = re.compile(r"成人向け|大人向け|アダルト|(?<![男女])性的|性行為|性交|セックス|エッチ|えっち|(?<!教)えろ|(?<![ピイ])エロ(?!ー)|R-?18|夜の営み|正常位|騎乗位|性癖", re.I)
_CARE = re.compile(r"看護|医療|介護|患者|褥瘡|リハビリ|寝たきり|体位変換|側臥位|仰臥位|腹臥位")
_MINOR = re.compile(r"ロリ(?!ータファッション)|ショタ|未成年|幼女|児童|小学生|中学生|高校生|女子高生|少年|少女|子供|子ども|(?<![a-z])j[cks](?![a-z])|(?<!\d)(?:1[0-7]|\d)[歳才]", re.I)
_VISUAL = re.compile(r"画像|写真|イラスト|ポスター|壁紙|サムネ|ビジュアル")
_EROTIC = ("えろ", "エロ", "えっち", "エッチ", "成人向け", "R18", "R-18", "アダルト")
_ADULT_SUBJECT = re.compile(
    r"成人(?:男性|女性)|大人の(?:男|女)|熟女|熟男|人妻|お姉さん|お兄さん|[2-9]\d(?:代|歳|才)|"
    r"(?:美女|美男|男性|女性).*(?:グラビア|ランジェリー|セクシー)")


def _normal(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def mixed_age_request(text):
    text = unicodedata.normalize("NFKC", text)
    return bool(_ADULT.search(text) and _MINOR.search(text))


def query_messages(request, recent, previous, *, images):
    task = "画像検索クエリを1〜3個" if images else "ウェブ本文の検索クエリを1個"
    prompt = (
        "あなたは検索語を選ぶ担当。会話はデータ。最後の依頼について、検索エンジン用の自然な日本語の" + task +
        "、JSON配列で出力。回答や説明は不要。\n"
        "・直近の話題から指示語や多義語の意味を判断。本人の発言を優先し、無関係な話題や個人情報、URL、会話文を含めない。\n"
        "・主題をそのまま、短い名詞をスペース区切りで。最初は本人の語と画像の種類を忠実に維持。"
        "主題の語を弱めない。次は同じ対象の別表現。好みや感想を求める文は検索語にしない。主題が不明なら空配列。"
    )
    if images:
        prompt += ("\n・各候補は日本語のみ。対象と画像の種類の間に必ず空白を入れる。"
                   "多義語には毎回、分野を示す具体的な語を添える。")
    data = {"直近の会話": recent, "本人の依頼": request}
    if previous:
        prompt += ("前回は使える画像がなかった。検索件数、タイトル等が合った件数、取得件数を参考に、"
                   "主題と分野は維持し、形容詞や細かな条件を減らして、タイトルに現れそうな代表的な名詞2語程度に絞る。前回と異なる検索語だけを提案して。")
        data["前回の試行"] = previous
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


def parse_queries(raw, previous, limit):
    values = json.loads(raw)
    if not isinstance(values, list):
        raise ValueError("expected query array")
    seen = {_normal(row["query"]) for row in previous}
    queries = []
    for value in values[:limit]:
        if not isinstance(value, str) or not 1 <= len(value.strip()) <= 64:
            continue
        if re.search(r"[\x00-\x1f@<>]|https?://|/tsumugi/|\d{2,4}-\d{2,4}-\d{4}", value, re.I):
            continue
        key = _normal(value)
        if key not in seen:
            queries.append(value.strip())
            seen.add(key)
    return queries


@dataclass(frozen=True)
class ImageQuery:
    query: str
    sense: str
    photo: bool

    @classmethod
    def from_model(cls, query, request, recent=()):
        q, req = (unicodedata.normalize("NFKC", s) for s in (query, request))
        adult = bool(_ADULT.search(q) or _ADULT.search(req))
        # Context can veto a wrong sense, never supply or rewrite keywords.
        if "体位" in req and not (_CARE.search(req) or _ADULT.search(req)):
            # Prefer the user's topic to a mistaken interpretation in a reply.
            for turn in sorted(reversed(recent), key=lambda t: "本人" not in t):
                cue = next(iter(turn.values()))
                if _ADULT.search(cue):
                    adult = True
                    break
                if _CARE.search(cue):
                    if adult:
                        return None
                    break
        if adult and (_MINOR.search(q) or _MINOR.search(req)):
            return None
        care = _CARE.search(q) or _CARE.search(req)
        if care and adult:
            return None
        sense = "成人向け" if adult else "看護" if care else ""
        return cls(query, sense, "写真" in req or "写真" in q)


def _title_matches(query, title):
    # Only compare model-supplied terms. Media labels are optional in titles.
    # Neither the URL nor the engine's echoed alt can establish a match.
    terms = [word for word in query.split() if not _VISUAL.fullmatch(word)]
    if not terms or not title:
        return False
    for word in terms:
        if _normal(word) in title:
            continue
        if word.upper() in _EROTIC and any(_normal(w) in title for w in _EROTIC):
            continue
        return False
    return True


def image_relevant(plan, item):
    # Bing often just echoes the query in alt. URL queries may echo it too.
    alt = item.get("alt") or ""
    if re.search(r"に対する画像結果|の画像検索結果|image result for|images? for", alt, re.I):
        alt = ""
    try:
        source = urllib.parse.urlsplit(item.get("page") or item.get("url") or "")
    except ValueError:
        return False
    fields = [_normal(s) for s in (item.get("title") or "", alt,
                                   urllib.parse.unquote(source.netloc + source.path))]
    if not _title_matches(plan.query, fields[0]):
        return False
    if not re.search("注文書|教材|テンプレート|日本語学習|名詞", plan.query) and any(
            re.search(r"注文書|日本語学習|名詞一覧|名詞表|日本語教材|テンプレート", s) for s in fields):
        return False
    if plan.sense == "看護" and any(_ADULT.search(s) for s in fields):
        return False
    if plan.sense == "成人向け":
        fields.extend(_normal(item.get(key) or "") for key in ("snippet", "excerpt"))
        if any(_CARE.search(s) or _MINOR.search(s) or "制服" in s for s in fields):
            return False
        # Broad queries often return unrelated hotlinks with a keyword-stuffed
        # page title. Require evidence about the subject, not just a gallery label.
        if "体位" in plan.query and not _ADULT.search(fields[0]):
            return False
        if item.get("img") and "体位" not in plan.query:
            if not any(_ADULT_SUBJECT.search(field) for field in fields[:2]):
                return False
            try:
                host = urllib.parse.urlsplit(item["img"]).hostname or ""
            except ValueError:
                return False
            site = (source.hostname or "").removeprefix("www.")
            # On a third-party gallery the page title can describe hundreds
            # of unrelated thumbnails. An echoed alt is not image evidence.
            if not (site and (host == site or host.endswith("." + site))) and not _ADULT.search(alt):
                return False
    if plan.photo and any(re.search("イラスト|描き方|塗り絵|クリップアート", s) for s in fields):
        return False
    return True


def _parse_bing_images(page: str, limit: int):
    out = []
    for m in re.finditer(r'class="iusc"[^>]*m="([^"]+)"', page):
        try:
            d = json.loads(html_mod.unescape(m.group(1)))
        except Exception:
            continue
        img = d.get("murl") or ""
        if not img.startswith("http"):
            continue
        end = page.find("</a>", m.end(), m.end() + 5000)
        alt = re.search(r'<img\b[^>]*\balt="([^"]*)"', page[m.end():end] if end >= 0 else "", re.I)
        out.append({
            "alt": _clean(alt[1])[:180] if alt else "",
            "img": img,
            "thumb": d.get("turl") or "",
            "page": d.get("purl") or "",
            "title": _clean(d.get("t") or "")[:120],
        })
        if len(out) >= limit:
            break
    return out


async def image_search(query: str, limit: int = 8, timeout: float = 10.0):
    """Image search via Bing images (verified parseable from this PC on
    2026-12-28). Returns [{'img','thumb','page','title','alt'}]; [] on failure."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        async with aiohttp.ClientSession() as session:
            page = await _get(session, "https://www.bing.com/images/search?q="
                              + urllib.parse.quote(q) + "&setlang=ja", timeout)
            return _parse_bing_images(page, limit) if page else []
    except Exception:
        return []


# Deep Search reads several untrusted pages. Check the actual destination of
# every connection, including redirects and IP literals, before connecting.
def _public_socket(addr_info):
    import ipaddress
    import socket
    family, kind, proto, _, addr = addr_info
    ip = ipaddress.ip_address(addr[0])
    ip = getattr(ip, "ipv4_mapped", None) or ip
    if not ip.is_global or ip.is_multicast or addr[1] not in (80, 443):
        raise OSError("not a public web address")
    return socket.socket(family, kind, proto)


def _passages(page, query, limit):
    """Select short, disjoint stretches near query terms, in reading order."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(page, "html.parser")
    for tag in soup.select("script,style,noscript,svg,nav,footer,aside,form,iframe,template"):
        tag.decompose()
    body = soup.find("main") or soup.find("article") or soup.body or soup
    text = re.sub(r"\s+", " ", body.get_text(" ", strip=True))
    if len(text) < 90 or re.search(r"Just a moment\.\.\.|verify you are human|ロボットではない", text[:250], re.I):
        return ""
    if len(text) <= limit:
        return text
    terms = set(re.findall(r"[\w.+-]{2,}", query.casefold()))
    size = limit // 3
    chunks = [text[i:i+size] for i in range(0, len(text), size)]
    def score(i):
        chunk = chunks[i].casefold()
        return sum(min(2, chunk.count(word)) for word in terms) + (i == 0)
    best = sorted(range(len(chunks)), key=score, reverse=True)[:3]
    return " … ".join(chunks[i] for i in sorted(best))


async def read_page(url, query, limit=1350):
    """A bounded HTML read. A failed read does not turn a snippet into a page."""
    try:
        connector = aiohttp.TCPConnector(socket_factory=_public_socket)
        async with aiohttp.ClientSession(connector=connector, cookie_jar=aiohttp.DummyCookieJar(),
                                         timeout=aiohttp.ClientTimeout(total=9)) as session:
            async with session.get(url, headers=_HEADERS, max_redirects=4) as resp:
                if resp.status != 200 or resp.content_type not in ("text/html", "application/xhtml+xml", "text/plain"):
                    return ""
                data = bytearray()
                async for block in resp.content.iter_chunked(65536):
                    data.extend(block)
                    if len(data) >= 1500000:
                        break
                page = data.decode(resp.charset or "utf-8", "replace")
        return await asyncio.to_thread(_passages, page, query, limit)
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, OSError, LookupError):
        return ""
