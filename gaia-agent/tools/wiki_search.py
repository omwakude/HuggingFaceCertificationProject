import asyncio
import re
import urllib.parse
from typing import Any, Literal
import httpx

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "gaia-agent/1.0 (omwakude-gaia-agent)"}

QueryMode = Literal[
    "search",
    "summary",
    "full_text",
    "sections",
    "section",
    "revisions",
    "opensearch",
    "raw",
]


def _make_url(title: str) -> str:
    slug = urllib.parse.quote(title.replace(" ", "_"), safe=":/()'")
    return f"https://en.wikipedia.org/wiki/{slug}"


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


async def _wiki_get(params: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
    params = {"format": "json", "formatversion": "2", **params}
    async with httpx.AsyncClient(headers=HEADERS, timeout=15.0) as client:
        for attempt in range(max_retries):
            resp = await client.get(WIKI_API, params=params)
            if resp.status_code in (429, 503) and attempt < max_retries - 1:
                retry_after = float(resp.headers.get("Retry-After", 2 ** attempt))
                print(f"[WIKI] HTTP {resp.status_code}, retrying in {retry_after}s...")
                await asyncio.sleep(retry_after)
                continue
            resp.raise_for_status()
            return resp.json()
    return {}


async def query_wikipedia(
    query: str = "",
    mode: QueryMode = "search",
    *,
    limit: int = 5,
    section: str | int | None = None,
    as_of: str | None = None,         # ISO timestamp for mode="revisions", e.g. "2022-12-31T23:59:59Z"
    max_chars: int | None = 12000,    # Set None for no truncation
    namespace: int = 0,               # 0 = main articles
    raw_params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """
    Unified MediaWiki Action API helper.
    - mode="search":     Keyword search (returns top `limit` hits with title, url, snippet)
    - mode="summary":    Lead/intro plain text of exact article `query`
    - mode="full_text":  Full plain text of exact article `query`
    - mode="sections":   Table of Contents (section index + title) of exact article `query`
    - mode="section":    Specific section content (plain text + raw wikitext for tables)
    - mode="revisions":  Historical wikitext of `query` as of `as_of` timestamp
    - mode="opensearch": Prefix/autocomplete search
    - mode="raw":        Pass any custom MediaWiki API `raw_params` dict directly
    """
    if mode == "search":
        data = await _wiki_get({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "srnamespace": namespace,
        })
        hits = data.get("query", {}).get("search", [])
        if not hits:
            print(f"[WIKI:search] No article found for: {query}")
            return None
        results = [
            {
                "title": h["title"],
                "url": _make_url(h["title"]),
                "snippet": _strip_html(h.get("snippet", "")),
            }
            for h in hits
        ]
        print(f"[WIKI:search] {query!r} -> {len(results)} hits (top: {results[0]['title']})")
        return {"mode": mode, "results": results}

    if mode in ("summary", "full_text"):
        params: dict[str, Any] = {
            "action": "query",
            "prop": "extracts",
            "titles": query,
            "explaintext": 1,
            "redirects": 1,
        }
        if mode == "summary":
            params["exintro"] = 1
        data = await _wiki_get(params)
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing"):
            print(f"[WIKI:{mode}] Page not found: {query}")
            return None
        page = pages[0]
        text = page.get("extract", "")
        if max_chars is not None and len(text) > max_chars:
            text = text[:max_chars] + "\n...[truncated]"
        title = page["title"]
        print(f"[WIKI:{mode}] {title} ({len(text)} chars)")
        return {"mode": mode, "title": title, "url": _make_url(title), "content": text}

    if mode == "sections":
        data = await _wiki_get({
            "action": "parse",
            "page": query,
            "prop": "sections",
            "redirects": 1,
        })
        if "error" in data:
            print(f"[WIKI:sections] Error for {query}: {data['error'].get('info')}")
            return None
        parsed = data["parse"]
        sections = [
            {"index": s["index"], "line": _strip_html(s["line"]), "level": s["level"]}
            for s in parsed.get("sections", [])
        ]
        title = parsed["title"]
        print(f"[WIKI:sections] {title} -> {len(sections)} sections")
        return {"mode": mode, "title": title, "url": _make_url(title), "sections": sections}

    if mode == "section":
        if section is None:
            raise ValueError("`section` index is required for mode='section'")
        data = await _wiki_get({
            "action": "parse",
            "page": query,
            "prop": "wikitext",
            "section": str(section),
            "redirects": 1,
        })
        if "error" in data:
            print(f"[WIKI:section] Error for {query}#{section}: {data['error'].get('info')}")
            return None
        parsed = data["parse"]
        text = parsed.get("wikitext", "")
        if max_chars is not None and len(text) > max_chars:
            text = text[:max_chars] + "\n...[truncated]"
        title = parsed["title"]
        print(f"[WIKI:section] {title} [section={section}] ({len(text)} chars)")
        return {
            "mode": mode,
            "title": title,
            "section": str(section),
            "url": _make_url(title),
            "content": text,
        }

    if mode == "revisions":
        params = {
            "action": "query",
            "prop": "revisions",
            "titles": query,
            "rvprop": "timestamp|content",
            "rvslots": "main",
            "rvlimit": 1,
            "redirects": 1,
        }
        if as_of:
            params["rvstart"] = as_of
            params["rvdir"] = "older"
        data = await _wiki_get(params)
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or not pages[0].get("revisions"):
            print(f"[WIKI:revisions] No revision found for {query} (as_of={as_of})")
            return None
        page = pages[0]
        rev = page["revisions"][0]
        content = rev["slots"]["main"]["content"]
        if max_chars is not None and len(content) > max_chars:
            content = content[:max_chars] + "\n...[truncated]"
        title = page["title"]
        print(f"[WIKI:revisions] {title} @ {rev['timestamp']} ({len(content)} chars)")
        return {
            "mode": mode,
            "title": title,
            "timestamp": rev["timestamp"],
            "url": _make_url(title),
            "content": content,
        }

    if mode == "opensearch":
        data = await _wiki_get({
            "action": "opensearch",
            "search": query,
            "limit": limit,
            "namespace": namespace,
        })
        titles, urls = data[1], data[3]
        results = [{"title": t, "url": u} for t, u in zip(titles, urls)]
        print(f"[WIKI:opensearch] {query!r} -> {len(results)} suggestions")
        return {"mode": mode, "results": results}

    if mode == "raw":
        if not raw_params:
            raise ValueError("`raw_params` dict is required for mode='raw'")
        data = await _wiki_get(raw_params)
        print(f"[WIKI:raw] keys={list(data.keys())}")
        return {"mode": mode, "data": data}

    raise ValueError(f"Unsupported mode: {mode}")