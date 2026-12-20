import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
import httpx

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

app = FastAPI(title="Tavily Search API")


async def search_tavily(
    query: str,
    max_results: int = 5,
    search_depth: Literal["basic", "advanced"] = "advanced",
    include_answer: bool = True,
    include_raw_content: bool = True,
    raw_content_max_chars: int = 4000,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Reusable search helper that queries Tavily and returns structured results."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Search query must not be empty.")

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY environment variable is not set.")

    payload_body = {
        "api_key": api_key,
        "query": cleaned_query,
        "max_results": max_results,
        "search_depth": search_depth,
        "include_answer": include_answer,
        "include_raw_content": include_raw_content,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(TAVILY_SEARCH_URL, json=payload_body)
        response.raise_for_status()
        payload = response.json()

    results: list[dict[str, Any]] = []
    for item in payload.get("results", [])[:max_results]:
        raw_content = item.get("raw_content") or ""
        if raw_content_max_chars > 0 and len(raw_content) > raw_content_max_chars:
            raw_content = raw_content[:raw_content_max_chars] + "... [truncated]"

        results.append(
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
                "raw_content": raw_content,
                "score": item.get("score"),
            }
        )

    return {
        "query": payload.get("query", cleaned_query),
        "answer": payload.get("answer") or "",
        "results": results,
    }


@app.get("/search")
async def search_endpoint(
    q: str = Query(..., min_length=1, description="Search query string"),
    max_results: int = Query(5, ge=1, le=20),
    search_depth: Literal["basic", "advanced"] = Query("advanced"),
    include_raw_content: bool = Query(True),
) -> dict[str, Any]:
    """FastAPI endpoint wrapping search_tavily."""
    try:
        return await search_tavily(
            query=q,
            max_results=max_results,
            search_depth=search_depth,
            include_raw_content=include_raw_content,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Tavily API error ({exc.response.status_code}): {exc.response.text}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Tavily request failed: {exc}",
        ) from exc