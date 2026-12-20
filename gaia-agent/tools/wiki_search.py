from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query
import httpx
from pydantic import BaseModel, Field

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_HEADERS = {
    "User-Agent": "FastAPI-Wiki-Client/1.0 (contact@example.com)",
}


class WikipediaArticle(BaseModel):
    page_id: int
    title: str
    url: str
    extract: str = ""
    word_count: int = 0


class WikipediaSearchResponse(BaseModel):
    query: str
    results: list[WikipediaArticle] = Field(default_factory=list)


async def search_wikipedia(
    query: str,
    max_results: int = 5,
    sentences: int = 3,
    client: httpx.AsyncClient | None = None,
    timeout: float = 10.0,
) -> WikipediaSearchResponse:
    """Reusable helper that searches Wikipedia and returns structured article summaries."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Search query must not be empty.")

    search_params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": cleaned_query,
        "srlimit": max_results,
        "srprop": "wordcount",
    }

    async def _get(http_client: httpx.AsyncClient, params: dict[str, Any]) -> dict[str, Any]:
        resp = await http_client.get(WIKIPEDIA_API_URL, params=params)
        resp.raise_for_status()
        return resp.json()

    if client is not None:
        search_payload = await _get(client, search_params)
    else:
        async with httpx.AsyncClient(timeout=timeout, headers=DEFAULT_HEADERS) as temp_client:
            search_payload = await _get(temp_client, search_params)

    hits = search_payload.get("query", {}).get("search", [])
    if not hits:
        return WikipediaSearchResponse(query=cleaned_query, results=[])

    page_ids = [str(hit["pageid"]) for hit in hits if "pageid" in hit]
    extract_params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|info",
        "inprop": "url",
        "pageids": "|".join(page_ids),
        "explaintext": "1",
        "exsentences": sentences,
        "exlimit": len(page_ids),
    }

    if client is not None:
        detail_payload = await _get(client, extract_params)
    else:
        async with httpx.AsyncClient(timeout=timeout, headers=DEFAULT_HEADERS) as temp_client:
            detail_payload = await _get(temp_client, extract_params)

    pages = detail_payload.get("query", {}).get("pages", {})
    word_counts = {
        int(hit["pageid"]): int(hit.get("wordcount", 0))
        for hit in hits
        if "pageid" in hit
    }

    results: list[WikipediaArticle] = []
    for pid_str in page_ids:
        page = pages.get(pid_str)
        if not isinstance(page, dict) or "missing" in page:
            continue
        pid = int(page["pageid"])
        results.append(
            WikipediaArticle(
                page_id=pid,
                title=str(page.get("title", "")),
                url=str(page.get("fullurl", f"https://en.wikipedia.org/?curid={pid}")),
                extract=str(page.get("extract", "")).strip(),
                word_count=word_counts.get(pid, 0),
            )
        )

    return WikipediaSearchResponse(query=cleaned_query, results=results)


router = APIRouter(tags=["wikipedia"])


@router.get("/wiki/search", response_model=WikipediaSearchResponse)
async def wiki_search_endpoint(
    q: str = Query(..., min_length=1, description="Wikipedia search query"),
    max_results: int = Query(5, ge=1, le=20),
    sentences: int = Query(3, ge=1, le=10),
) -> WikipediaSearchResponse:
    """FastAPI endpoint wrapping search_wikipedia."""
    try:
        client: httpx.AsyncClient | None = getattr(router, "http_client", None)
        return await search_wikipedia(
            query=q,
            max_results=max_results,
            sentences=sentences,
            client=client,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Wikipedia request failed: {exc}",
        ) from exc


# Optional standalone app wiring (matches your lifespan pattern)
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(10.0),
        headers=DEFAULT_HEADERS,
    ) as client:
        app.state.http_client = client
        router.http_client = client  # type: ignore[attr-defined]
        yield


app = FastAPI(title="Wikipedia Search API", lifespan=lifespan)
app.include_router(router)