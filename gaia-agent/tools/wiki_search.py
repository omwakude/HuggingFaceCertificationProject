import json
import logging
import time
import requests

# Configure exhaustive console logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)-8s | %(funcName)s:%(lineno)d | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("wiki_search")

# Enable verbose HTTP wire-level logging from urllib3/requests
logging.getLogger("urllib3").setLevel(logging.DEBUG)

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "gaia-agent/1.0 (contact: developer@example.com)"}

# Set your query string here — this will be sent every time you run the script
SEARCH_QUERY = "only Featured Article on English Wikipedia about a dinosaur that was promoted in November 2016?"


def get_relevant_article(query: str) -> str:
    logger.info("=== Starting Wikipedia article fetch ===")
    logger.debug(f"Input query={query!r} (length={len(query)})")

    if not query or not query.strip():
        logger.warning("Empty or whitespace-only query provided; returning empty string.")
        return ""

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 1,
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "format": "json",
    }

    logger.debug(f"Target endpoint: {WIKI_API}")
    logger.debug(f"Request headers: {HEADERS}")
    logger.debug(f"Request query params: {json.dumps(params, indent=2)}")

    start_time = time.perf_counter()
    try:
        logger.info("Sending HTTP GET request to MediaWiki Action API...")
        res = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            f"Received HTTP {res.status_code} ({res.reason}) in {elapsed_ms:.2f} ms"
        )
        logger.debug(f"Final resolved URL: {res.url}")
        logger.debug(f"Response headers: {dict(res.headers)}")
        logger.debug(f"Raw response byte length: {len(res.content)} bytes")

        if res.status_code == 429:
            logger.error(
                f"Rate limited (429)! Retry-After={res.headers.get('Retry-After')}"
            )

        res.raise_for_status()

    except requests.exceptions.Timeout as e:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.exception(f"Request timed out after {elapsed_ms:.2f} ms: {e}")
        raise
    except requests.exceptions.HTTPError as e:
        logger.exception(f"HTTP error occurred: {e} | Body preview: {res.text[:500]!r}")
        raise
    except requests.exceptions.RequestException as e:
        logger.exception(f"Network/request failure: {e}")
        raise

    try:
        payload = res.json()
        logger.debug(f"Top-level JSON keys: {list(payload.keys())}")
    except ValueError as e:
        logger.exception(f"Failed to parse JSON response: {e} | Raw text: {res.text[:500]!r}")
        raise

    if "warnings" in payload:
        logger.warning(f"MediaWiki API warnings: {json.dumps(payload['warnings'])}")
    if "error" in payload:
        logger.error(f"MediaWiki API error payload: {json.dumps(payload['error'])}")

    query_block = payload.get("query", {})
    logger.debug(f"'query' block keys: {list(query_block.keys())}")

    if "normalized" in query_block:
        logger.debug(f"Title normalizations applied: {query_block['normalized']}")
    if "redirects" in query_block:
        logger.info(f"Redirects followed: {query_block['redirects']}")

    pages = query_block.get("pages", {})
    logger.info(f"Number of pages returned in 'pages' dict: {len(pages)}")

    if not pages:
        logger.warning(f"No matching Wikipedia pages found for query={query!r}.")
        return ""

    logger.debug(f"Returned page IDs: {list(pages.keys())}")
    page_id, page = next(iter(pages.items()))

    logger.info(
        f"Selected page -> pageid={page_id}, title={page.get('title')!r}, ns={page.get('ns')}"
    )
    logger.debug(f"Selected page object keys: {list(page.keys())}")

    if "missing" in page:
        logger.warning(f"Page marked as 'missing' by MediaWiki: {page}")

    extract = page.get("extract", "")
    line_count = len(extract.splitlines()) if extract else 0
    word_count = len(extract.split()) if extract else 0

    logger.info(
        f"Extracted article text: {len(extract)} chars, {word_count} words, {line_count} lines"
    )
    logger.debug(f"Extract preview (first 200 chars): {extract[:200]!r}")
    logger.debug(f"Extract preview (last 200 chars): {extract[-200:]!r}")
    logger.info("=== Completed Wikipedia article fetch ===")

    return extract


if __name__ == "__main__":
    article_text = get_relevant_article(SEARCH_QUERY)
    logger.info(f"Returned string length to caller: {len(article_text)}")
    print("\n--- ARTICLE OUTPUT ---\n")
    print(article_text)