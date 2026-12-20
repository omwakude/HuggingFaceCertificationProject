from io import BytesIO
import re
from typing import Any
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Query
import httpx
from pypdf import PdfReader

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

app = FastAPI(title="Page Fetcher API")


def _validate_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    return cleaned


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        tag.decompose()

    for tr in soup.find_all("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
        if any(cells):
            tr.replace_with("\n| " + " | ".join(cells) + " |\n")

    raw = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
    return "\n".join(line for line in lines if line)


def _pdf_to_text(raw_bytes: bytes, max_pages: int = 30) -> str:
    reader = PdfReader(BytesIO(raw_bytes))
    chunks: list[str] = []
    for idx, page in enumerate(reader.pages[:max_pages], start=1):
        text = (page.extract_text() or "").strip()
        if text:
            chunks.append(f"--- Page {idx} ---\n{text}")
    return "\n\n".join(chunks)


async def fetch_page(
    url: str,
    timeout: float = 20.0,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """
    Reusable async page fetcher.
    Accepts a page/PDF URL and returns the full extracted text plus metadata.
    """
    validated_url = _validate_url(url)

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers=DEFAULT_HEADERS,
    ) as client:
        response = await client.get(validated_url)
        response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()
    final_url = str(response.url)

    if "application/pdf" in content_type or final_url.lower().endswith(".pdf"):
        content = _pdf_to_text(response.content)
        doc_type = "pdf"
    else:
        content = _html_to_text(response.text)
        doc_type = "html"

    truncated = False
    if max_chars is not None and len(content) > max_chars:
        content = content[:max_chars]
        truncated = True

    return {
        "url": final_url,
        "status_code": response.status_code,
        "doc_type": doc_type,
        "char_count": len(content),
        "truncated": truncated,
        "content": content,
    }


@app.get("/fetch-page")
async def fetch_page_endpoint(
    url: str = Query(..., min_length=1, description="Full http(s) page or PDF URL"),
    max_chars: int | None = Query(None, ge=100, description="Optional character cap"),
) -> dict[str, Any]:
    """FastAPI endpoint exposing fetch_page."""
    try:
        return await fetch_page(url=url, max_chars=max_chars)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch page: {exc}",
        ) from exc