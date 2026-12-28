#!/usr/bin/env python3
"""Unit tests for TSUMUGI web-search trigger + capability classification.
Extracts only the trigger-definition region from tsumugi_coord.py so the
heavy coordinator module does not need importing."""
import re

SRC = open("scripts/tsumugi_coord.py", encoding="utf-8").read()
start = SRC.index("# --- Web search trigger")
end = SRC.index("# --- Search-result images")
ns = {"re": re}
exec(SRC[start:end], ns)
reason = ns["_web_search_reason"]
capable = ns["_is_capability_question"]

CASES = [
    # (text, expected_reason, expected_capability)
    # Capability questions: never fire, classified as capability
    ("ネット検索できるでしょ？", None, True),
    ("ネット見れるの？", None, True),
    ("検索できる？", None, True),
    ("ネット使える？", None, True),
    ("検索できるなら明日の天気教えて", "explicit", False),
    # The user's real browse utterance (site cue + browse verb)
    ("ネットでピクシブでロリとお姉さんのR-18開いて見た上で決めて欲しいなー", "browse", False),
    # No-site-name browse requests (follow-up broadening)
    ("ネットで見てきて", "explicit", False),
    ("ちょっと探してきて、近くのラーメン屋", "browse", False),
    ("ちょっと調べてきて", "explicit", False),
    ("ググって", "explicit", False),
    ("ネットで確認してきて、明日の天気", "browse", False),
    ("見てきて。明日の天気", "browse", False),
    # Guards: past-tense reports
    ("さっきネットで見てきた動画の話なんだけど", None, False),
    ("ネットで見てきた動画の感想を言って", None, False),
    ("昨日ネットで探してた件、覚えてる？", None, False),
    # Guards: memory / emotion talk (also with explicit verbs)
    ("友達が同じクラスじゃなかったらと思うと不安", None, False),
    ("私の名前覚えてる？", None, False),
    ("私の気持ちを調べて", None, False),
    # Media reference is not a browse request
    ("写真見てきて", None, False),
    # Ordinary topic / explicit searches still fire
    ("今日の天気は？", "topic", False),
    ("今日のニュースを調べて", "explicit", False),
    ("最近のAIニュース教えて", "topic", False),
]

fails = 0
for text, want_reason, want_cap in CASES:
    got_reason = reason(text)
    got_cap = capable(text)
    ok = got_reason == want_reason and got_cap == want_cap
    if not ok:
        fails += 1
    print(f"{'OK ' if ok else 'FAIL'} reason={got_reason!r} (want {want_reason!r}) "
          f"cap={got_cap} (want {want_cap}) :: {text}")
print(f"\n{len(CASES) - fails}/{len(CASES)} passed")
raise SystemExit(1 if fails else 0)
