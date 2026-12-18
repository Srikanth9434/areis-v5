"""play_youtube: search YouTube and open the top video in the default browser.

No API key: we fetch the public search results page and read the first
`videoRenderer` out of its embedded ytInitialData JSON (Shorts and ads use
different renderers, so they're skipped). If YouTube changes that markup, a
plain regex fallback finds the first videoId, and failing that we open the
search results page so the user still gets something.

Autoplay note: Edge/Chrome autoplay YouTube with sound once you've played
videos on youtube.com in that browser before. On a fresh profile the first
video may load paused.
"""
from __future__ import annotations

import json
import re
import webbrowser
from urllib.parse import quote_plus

import requests

from . import Tool, ToolResult

SEARCH_URL = "https://www.youtube.com/results"
WATCH_URL = "https://www.youtube.com/watch?v={}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
COOKIES = {"CONSENT": "YES+1"}  # skips the EU cookie-consent interstitial

_INITIAL_DATA = re.compile(r"var ytInitialData\s*=\s*(\{.*?\});\s*</script>", re.S)
_VIDEO_ID = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')


def _iter_key(node, key):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                yield v
            else:
                yield from _iter_key(v, key)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_key(item, key)


def _text(obj) -> str:
    if not isinstance(obj, dict):
        return ""
    if "simpleText" in obj:
        return obj["simpleText"]
    return "".join(r.get("text", "") for r in obj.get("runs", []))


def search_first_video(query: str) -> dict | None:
    r = requests.get(SEARCH_URL, params={"search_query": query}, headers=HEADERS, cookies=COOKIES, timeout=10)
    r.raise_for_status()
    html = r.text

    m = _INITIAL_DATA.search(html)
    if m:
        try:
            data = json.loads(m.group(1))
            for vr in _iter_key(data, "videoRenderer"):
                if isinstance(vr, dict) and vr.get("videoId"):
                    return {
                        "video_id": vr["videoId"],
                        "title": _text(vr.get("title")),
                        "channel": _text(vr.get("ownerText")),
                        "duration": _text(vr.get("lengthText")),
                    }
        except json.JSONDecodeError:
            pass

    m = _VIDEO_ID.search(html)
    if m:
        return {"video_id": m.group(1), "title": "", "channel": "", "duration": ""}
    return None


def play_youtube(query: str) -> ToolResult:
    query = (query or "").strip()
    if not query:
        return ToolResult(ok=False, error="empty search query")

    try:
        video = search_first_video(query)
    except requests.RequestException as e:
        video = None
        search_error = f"{e.__class__.__name__}: {e}"
    else:
        search_error = ""

    if video is None:
        url = f"{SEARCH_URL}?search_query={quote_plus(query)}"
        webbrowser.open(url)
        return ToolResult(
            ok=False,
            say=f"I couldn't pick a video for {query}, so I opened the YouTube search results.",
            data={"query": query, "url": url, "fallback": "search_page"},
            error=search_error or "no video found in search results",
        )

    url = WATCH_URL.format(video["video_id"])
    webbrowser.open(url)
    title = video["title"] or query
    return ToolResult(ok=True, say=f"Playing {title} on YouTube.", data={"query": query, "url": url, **video})


# Words that say nothing about *which* video. A query made only of these is too vague to search.
_VAGUE = {
    "a", "an", "the", "that", "this", "it", "one", "some", "something", "anything", "song", "songs",
    "music", "video", "videos", "track", "tune", "good", "nice", "random", "again", "me", "my", "play",
    "on", "youtube", "please", "favorite", "favourite", "new", "old", "same", "other", "another",
}


def youtube_ambiguity(args: dict) -> str | None:
    words = re.findall(r"[a-z0-9']+", str(args.get("query", "")).lower())
    if not [w for w in words if w not in _VAGUE]:
        return "Which song or video do you mean? Tell me a title or an artist."
    return None


TOOL = Tool(
    name="play_youtube",
    description="Search YouTube and play the top matching video in the browser. "
    "Use for any request to play a song, music video, or video on YouTube.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query, e.g. song title and artist. Leave out words like 'play' and 'on YouTube'.",
            }
        },
        "required": ["query"],
    },
    fn=play_youtube,
    risk="low",  # opening a video is trivially undone
    ambiguity=youtube_ambiguity,
    describe=lambda a: f"play '{a.get('query', '')}' on YouTube",
    keywords=("play", "song", "music", "video", "youtube"),
)
