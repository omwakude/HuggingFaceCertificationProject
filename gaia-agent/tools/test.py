import asyncio
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

# Allow running from project root even if wiki_search.py is inside tools/
ROOT = Path(__file__).resolve().parent
if (ROOT / "tools" / "wiki_search.py").exists() and str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from wiki_search import app, search_wikipedia


def log_step(step: str, title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"[{step}] {title}")
    print(f"{'=' * 72}")


def log_kv(key: str, value: Any) -> None:
    print(f"  {key:<18}: {value}")


async def test_helper_direct() -> None:
    log_step("PHASE 1", "DIRECT ASYNC HELPER CALL (wiki_search.search_wikipedia)")

    query = "Mercedes Sosa"
    max_results = 3
    sentences = 2

    log_kv("INPUT_QUERY", query)
    log_kv("MAX_RESULTS", max_results)
    log_kv("SENTENCES", sentences)

    t0 = time.perf_counter()
    response = await search_wikipedia(
        query=query,
        max_results=max_results,
        sentences=sentences,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    log_kv("STATUS", "SUCCESS")
    log_kv("LATENCY_MS", f"{elapsed_ms:.1f} ms")
    log_kv("RETURNED_COUNT", len(response.results))

    assert response.query == query
    assert len(response.results) > 0, "Expected at least one Wikipedia result"

    for idx, item in enumerate(response.results, start=1):
        print(f"\n  --- Result #{idx} ---")
        log_kv("  page_id", item.page_id)
        log_kv("  title", item.title)
        log_kv("  word_count", item.word_count)
        log_kv("  url", item.url)
        preview = (item.extract[:140] + "...") if len(item.extract) > 140 else item.extract
        log_kv("  extract_preview", preview)


def test_fastapi_endpoints() -> None:
    log_step("PHASE 2", "FASTAPI ENDPOINT + LIFESPAN CLIENT TESTS (/wiki/search)")

    with TestClient(app) as client:
        has_shared_client = isinstance(getattr(app.state, "http_client", None), httpx.AsyncClient)
        log_kv("LIFESPAN_CLIENT", f"initialized={has_shared_client}")
        assert has_shared_client, "Expected app.state.http_client to be initialized"

        # Case A: Valid Search
        print("\n  [Case 2A] GET /wiki/search?q=Giganotosaurus&max_results=2&sentences=2")
        t0 = time.perf_counter()
        res_ok = client.get(
            "/wiki/search",
            params={"q": "Giganotosaurus", "max_results": 2, "sentences": 2},
        )
        ms_ok = (time.perf_counter() - t0) * 1000
        log_kv("  HTTP_STATUS", res_ok.status_code)
        log_kv("  LATENCY_MS", f"{ms_ok:.1f} ms")
        assert res_ok.status_code == 200
        payload = res_ok.json()
        log_kv("  TOP_HIT_TITLE", payload["results"][0]["title"])
        log_kv("  TOP_HIT_URL", payload["results"][0]["url"])

        # Case B: Zero Hits
        print("\n  [Case 2B] GET /wiki/search?q=zzxqjvbnm998877 (Zero-Hit Handling)")
        res_empty = client.get("/wiki/search", params={"q": "zzxqjvbnm998877"})
        log_kv("  HTTP_STATUS", res_empty.status_code)
        log_kv("  BODY", res_empty.json())
        assert res_empty.status_code == 200
        assert res_empty.json()["results"] == []

        # Case C: Whitespace-only query -> HTTP 400
        print("\n  [Case 2C] GET /wiki/search?q=%20%20%20 (Whitespace -> HTTP 400)")
        res_400 = client.get("/wiki/search", params={"q": "   "})
        log_kv("  HTTP_STATUS", res_400.status_code)
        log_kv("  ERROR_DETAIL", res_400.json())
        assert res_400.status_code == 400

        # Case D: Out-of-bounds parameter -> HTTP 422
        print("\n  [Case 2D] GET /wiki/search?q=Python&max_results=99 (Validation -> HTTP 422)")
        res_422 = client.get("/wiki/search", params={"q": "Python", "max_results": 99})
        log_kv("  HTTP_STATUS", res_422.status_code)
        assert res_422.status_code == 422


async def main() -> None:
    print("STARTING wiki_search.py VERIFICATION SUITE")
    await test_helper_direct()
    test_fastapi_endpoints()
    log_step("SUMMARY", "ALL CHECKS PASSED SUCCESSFULLY")


if __name__ == "__main__":
    asyncio.run(main())