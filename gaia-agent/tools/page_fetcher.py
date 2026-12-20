import io
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

__all__ = ["fetch_page"]

HEADERS = {"User-Agent": "gaia-agent/1.0 (contact: developer@example.com)"}
TEST_URL = "https://en.wikipedia.org/wiki/Mercedes_Sosa"


def fetch_page(url: str, max_chars: int = 15000) -> str:
    res = requests.get(url, headers=HEADERS, timeout=20)
    res.raise_for_status()

    content_type = res.headers.get("Content-Type", "").lower()

    # Handle PDF links (e.g., research papers)
    if "application/pdf" in content_type or url.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(res.content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text.strip()[:max_chars]

    # Handle standard HTML pages
    soup = BeautifulSoup(res.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
    return "\n".join(lines)[:max_chars]


if __name__ == "__main__":
    print(fetch_page(TEST_URL))