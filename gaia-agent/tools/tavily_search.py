import json
import os
from tavily import TavilyClient

# Ensure TAVILY_API_KEY is set in your environment, or pass api_key="tvly-..." directly
client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

SEARCH_QUERY = "om wakude"

response = client.search(query=SEARCH_QUERY)
print(json.dumps(response, indent=2))