import asyncio
import json
import os
import re
from typing import Any
from tavily import AsyncTavilyClient

__all__ = ["search_tavily", "extract_tavily"]

# Strips MathJax/LaTeX macro definitions (e.g., LibreTexts \newcommand blocks)
_LATEX_MACRO_RE = re.compile(r"\\+\(\s*\\+newcommand\{[^)]*\}\s*\\+\)", re.DOTALL)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _clean_boilerplate(text: str) -> str:
    if not text:
        return ""
    cleaned = _LATEX_MACRO_RE.sub("", text)
    # Remove any standalone \newcommand lines that weren't wrapped in \( ... \)
    lines = [
        line
        for line in cleaned.splitlines()
        if "\\newcommand{" not in line and "MindTouch.Deki.Logic" not in line
    ]
    cleaned = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def _get_client() -> AsyncTavilyClient:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY environment variable is not set.")
    return AsyncTavilyClient(api_key=api_key)


async def search_tavily(
    query: str,
    max_results: int = 5,
    search_depth: str = "advanced",
    include_answer: bool = True,
    include_raw_content: bool = False,
    raw_content_max_chars: int = 4000,
    include_domains: list[str] | None = None,
) -> dict[str, Any]:
    client = _get_client()
    kwargs: dict[str, Any] = {
        "query": query,
        "max_results": max_results,
        "search_depth": search_depth,
        "include_answer": include_answer,
        "include_raw_content": include_raw_content,
    }
    if include_domains:
        kwargs["include_domains"] = include_domains

    raw = await client.search(**kwargs)

    cleaned_results = []
    for item in raw.get("results", []):
        entry: dict[str, Any] = {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": _clean_boilerplate(item.get("content", "")),
        }
        if include_raw_content and item.get("raw_content"):
            text = _clean_boilerplate(item["raw_content"])
            if len(text) > raw_content_max_chars:
                text = text[:raw_content_max_chars] + "\n...[truncated]"
            entry["raw_content"] = text
        cleaned_results.append(entry)

    return {
        "query": query,
        "include_domains": include_domains or [],
        "answer": raw.get("answer", ""),
        "results": cleaned_results,
    }


async def extract_tavily(
    url: str,
    max_chars: int = 20000,
) -> dict[str, Any]:
    """Fetch full clean markdown/text content from a specific URL using Tavily Extract."""
    client = _get_client()
    raw = await client.extract(urls=[url])

    results = raw.get("results", [])
    if not results:
        failed = raw.get("failed_results", [])
        return {
            "url": url,
            "content": "",
            "error": failed[0].get("error", "Extraction failed") if failed else "No content returned",
        }

    text = _clean_boilerplate(results[0].get("raw_content", "") or "")
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars] + "\n...[truncated]"

    return {
        "url": results[0].get("url", url),
        "char_count": len(text),
        "truncated": truncated,
        "content": text,
    }


if __name__ == "__main__":
    response = asyncio.run(
        search_tavily(
            "Introductory Chemistry 1.E Exercises Alviar-Agnew",
            include_domains=["libretexts.org"],
        )
    )
    print(json.dumps(response, indent=2, ensure_ascii=False))