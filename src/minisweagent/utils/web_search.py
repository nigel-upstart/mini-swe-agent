"""A host-side search tool shared by the LiteLLM chat and Responses models."""

import json
import os

import requests

MAX_QUERY_LENGTH = 400
RESULT_COUNT = 5
BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
WEB_SEARCH_FUNCTION = {
    "name": "web_search",
    "description": (
        "Search the public web for current information. Returns titles, URLs, and untrusted snippets. "
        "Do not include secrets or private data in the query."
    ),
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "Search terms (1–400 characters)"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}


def format_search_results(payload: dict) -> str:
    results = [
        {"title": item["title"][:300], "url": item["url"], "snippet": (item.get("description") or "")[:600]}
        for item in payload.get("web", {}).get("results", [])[:RESULT_COUNT]
    ]
    return json.dumps({"results": results}, ensure_ascii=False)


def web_search(query: str) -> dict:
    """Send just the search query to Brave, without involving the shell or fetching result URLs."""
    failure = {"returncode": 1, "exception_info": ""}
    if not (key := os.getenv("BRAVE_SEARCH_API_KEY")):
        return {**failure, "output": "Web search requires BRAVE_SEARCH_API_KEY."}
    try:
        response = requests.get(
            BRAVE_SEARCH_URL,
            headers={"Accept": "application/json", "X-Subscription-Token": key},
            params={"q": query, "count": RESULT_COUNT},
            timeout=15,
            allow_redirects=False,
        )
        if response.status_code != 200:
            return {**failure, "output": f"Brave Search returned HTTP {response.status_code}."}
        return {"returncode": 0, "output": format_search_results(response.json()), "exception_info": ""}
    except (requests.RequestException, AttributeError, KeyError, TypeError):
        return {**failure, "output": "Could not retrieve valid results from Brave Search."}
