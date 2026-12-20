import json
import os
from tavily import TavilyClient

__all__ = ["search_tavily"]

SEARCH_QUERY = "om wakude"


def search_tavily(query: str, max_results: int = 5, include_raw_content: bool = False) -> dict:
    # Ensure TAVILY_API_KEY is set in your environment, or pass api_key="tvly-..." directly
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    return client.search(
        query=query,
        max_results=max_results,
        include_raw_content=include_raw_content,
    )


if __name__ == "__main__":
    response = search_tavily(SEARCH_QUERY)
    print(json.dumps(response, indent=2))