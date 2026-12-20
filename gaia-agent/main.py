
import os
import re
import json
from io import BytesIO
from pathlib import Path
from contextlib import asynccontextmanager
from operator import add
from typing import Any, Literal, Annotated

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from google import genai
from google.genai import types

from langgraph.graph import StateGraph, START, END


# ============================================================
# 1. CONFIGURATION
# ============================================================

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"

ATTACHMENT_DIR = Path("attachments")
ATTACHMENT_DIR.mkdir(exist_ok=True)

DEFAULT_HEADERS = {
    "User-Agent": "AgenticResearchAssistant/1.0"
}


# ============================================================
# 2. PYDANTIC MODELS
# ============================================================

class ClerkPlan(BaseModel):
    direct_answer: str = ""
    search_tool: str = ""
    wikipedia_tool: str = ""
    page_fetcher_tool: str = ""
    attachment_tool: str = ""


class ResearchRequest(BaseModel):
    question: str
    file_name: str | None = None
    max_iterations: int = Field(default=5, ge=1, le=10)


class ToolOutputRecord(TypedDict):
    iteration: int
    tool: str
    input: str
    output: str


# ============================================================
# 3. SHARED GRAPH STATE
# ============================================================

class ClerkState(TypedDict):
    question: str
    file_name: str | None

    # Append-only history
    tool_outputs: Annotated[list[ToolOutputRecord], add]

    plan: dict[str, str]

    final_answer: str | None

    iteration: int
    max_iterations: int


# ============================================================
# 4. TOOL 1: PAGE FETCHER
# ============================================================

def html_to_text(html: str) -> str:

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup([
        "script", "style", "noscript",
        "svg", "nav", "footer", "header"
    ]):
        tag.decompose()

    for tr in soup.find_all("tr"):

        cells = [
            cell.get_text(" ", strip=True)
            for cell in tr.find_all(["th", "td"])
        ]

        if any(cells):
            tr.replace_with(
                "\n| " + " | ".join(cells) + " |\n"
            )

    raw = soup.get_text(separator="\n")

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in raw.splitlines()
    ]

    return "\n".join(line for line in lines if line)


def pdf_to_text(raw_bytes: bytes) -> str:

    reader = PdfReader(BytesIO(raw_bytes))

    chunks = []

    for idx, page in enumerate(reader.pages[:30], start=1):

        page_text = (page.extract_text() or "").strip()

        if page_text:
            chunks.append(
                f"--- Page {idx} ---\n{page_text}"
            )

    return "\n\n".join(chunks)


async def page_fetcher_tool(url: str) -> str:

    url = url.strip()

    if not url.startswith(("http://", "https://")):
        raise ValueError("Invalid URL")

    async with httpx.AsyncClient(
        timeout=20,
        follow_redirects=True,
        headers=DEFAULT_HEADERS
    ) as client:

        response = await client.get(url)
        response.raise_for_status()

    content_type = response.headers.get(
        "content-type", ""
    ).lower()

    final_url = str(response.url)

    if (
        "application/pdf" in content_type
        or final_url.lower().endswith(".pdf")
    ):

        content = pdf_to_text(response.content)

    else:

        content = html_to_text(response.text)

    return json.dumps({
        "url": final_url,
        "content": content[:20000]
    }, ensure_ascii=False)


# ============================================================
# 5. TOOL 2: TAVILY SEARCH
# ============================================================

async def search_tool(query: str) -> str:

    query = query.strip()

    if not query:
        raise ValueError("Empty search query")

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise RuntimeError("TAVILY_API_KEY missing")

    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": 5,
        "search_depth": "advanced",
        "include_answer": True,
        "include_raw_content": True
    }

    async with httpx.AsyncClient(timeout=20) as client:

        response = await client.post(
            TAVILY_SEARCH_URL,
            json=payload
        )

        response.raise_for_status()

        data = response.json()

    results = []

    for item in data.get("results", []):

        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "raw_content": (
                item.get("raw_content") or ""
            )[:4000],
            "score": item.get("score")
        })

    return json.dumps({
        "query": data.get("query", query),
        "answer": data.get("answer", ""),
        "results": results
    }, ensure_ascii=False)


# ============================================================
# 6. TOOL 3: WIKIPEDIA SEARCH
# ============================================================

async def wikipedia_tool(title: str) -> str:

    title = title.strip()

    if not title:
        raise ValueError("Empty Wikipedia title")

    search_params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": title,
        "srlimit": 3,
        "srprop": "wordcount"
    }

    async with httpx.AsyncClient(
        timeout=15,
        headers=DEFAULT_HEADERS
    ) as client:

        response = await client.get(
            WIKIPEDIA_API_URL,
            params=search_params
        )

        response.raise_for_status()

        search_data = response.json()

        hits = search_data.get(
            "query", {}
        ).get("search", [])

        if not hits:
            return json.dumps({
                "title": title,
                "results": []
            })

        page_ids = [
            str(hit["pageid"])
            for hit in hits
        ]

        detail_params = {
            "action": "query",
            "format": "json",
            "prop": "extracts|info",
            "inprop": "url",
            "pageids": "|".join(page_ids),
            "explaintext": "1",
            "exsentences": 5
        }

        response = await client.get(
            WIKIPEDIA_API_URL,
            params=detail_params
        )

        response.raise_for_status()

        detail_data = response.json()

    pages = detail_data.get(
        "query", {}
    ).get("pages", {})

    results = []

    for page in pages.values():

        if "missing" in page:
            continue

        results.append({
            "page_id": page.get("pageid"),
            "title": page.get("title"),
            "url": page.get("fullurl"),
            "extract": page.get("extract", "")
        })

    return json.dumps({
        "requested_title": title,
        "results": results
    }, ensure_ascii=False)


# ============================================================
# 7. TOOL 4: ATTACHMENT READER
# ============================================================

def attachment_tool(file_name: str) -> str:

    safe_name = Path(file_name).name

    if safe_name != file_name:
        raise ValueError("Invalid filename")

    file_path = ATTACHMENT_DIR / safe_name

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Attachment not found: {safe_name}"
        )

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":

        reader = PdfReader(str(file_path))

        chunks = []

        for idx, page in enumerate(
            reader.pages[:30], start=1
        ):

            page_text = page.extract_text() or ""

            if page_text.strip():
                chunks.append(
                    f"--- Page {idx} ---\n{page_text}"
                )

        content = "\n\n".join(chunks)

    elif suffix == ".txt":

        content = file_path.read_text(
            encoding="utf-8"
        )

    else:

        raise ValueError(
            "Only PDF and TXT attachments are supported"
        )

    return json.dumps({
        "file_name": safe_name,
        "content": content[:20000]
    }, ensure_ascii=False)


# ============================================================
# 8. TOOL REGISTRY
# ============================================================

TOOL_REGISTRY = {

    "search_tool": search_tool,

    "wikipedia_tool": wikipedia_tool,

    "page_fetcher_tool": page_fetcher_tool,

    "attachment_tool": attachment_tool

}

TOOL_KEYS = tuple(TOOL_REGISTRY.keys())


# ============================================================
# 9. GEMINI SYSTEM PROMPT
# ============================================================

CLERK_SYSTEM_PROMPT = """
You are a meticulous Agentic Research Assistant.

Your responsibility is to answer the user's question using
verified evidence from the available tools.

Never invent facts, URLs, filenames or sources.

AVAILABLE TOOLS:

1. search_tool:
   Search the internet using Tavily.
   Input: concise search query.

2. wikipedia_tool:
   Search English Wikipedia.
   Input: exact article title or a specific title to look up.

3. page_fetcher_tool:
   Extract content from a webpage or PDF.
   Input: exact HTTP/HTTPS URL.
   Only use URLs supplied by the user or returned by
   previous tool results.

4. attachment_tool:
   Read an existing local PDF or TXT attachment.
   Input: exact filename supplied in file_name metadata.

DECISION RULES:

PATH A:
If the question can be answered completely using only
the question and already available evidence, populate
direct_answer.

Do not use external knowledge or parametric memory
for factual claims.

PATH B:
If external information is needed, leave direct_answer
empty and select the appropriate tools.

If the user provides an attachment, prioritize
attachment_tool.

If search results contain useful URLs, use page_fetcher_tool
in a subsequent iteration when full content is needed.

Use wikipedia_tool when Wikipedia is relevant.

You can call multiple tools in one iteration.

After receiving tool results:
- Examine the actual evidence.
- Decide whether more research is necessary.
- Do not repeat identical tool calls.
- Do not claim that dummy or failed tool results
  confirm a fact.
- Answer only when evidence is sufficient.

If evidence is insufficient, clearly state that.

OUTPUT:
Return ONLY valid JSON matching the provided schema.
No markdown fences or extra keys.
"""


# ============================================================
# 10. BUILD USER PROMPT
# ============================================================

def build_user_prompt(state: ClerkState) -> str:

    payload = {

        "iteration": state["iteration"],

        "max_iterations": state["max_iterations"],

        "question": state["question"],

        "file_name": state.get("file_name"),

        "tool_outputs": state.get("tool_outputs", [])

    }

    return json.dumps(
        payload,
        ensure_ascii=False,
        indent=2
    )


# ============================================================
# 11. NODE A: GEMINI PLANNER
# ============================================================

async def node_a_clerk(state: ClerkState) -> dict:

    iteration = state["iteration"]

    max_iterations = state["max_iterations"]

    if iteration > max_iterations:

        return {
            "plan": ClerkPlan().model_dump(),

            "final_answer": (
                "Research stopped because the maximum "
                "number of iterations was reached. "
                "Available evidence: "
                + json.dumps(state["tool_outputs"])
            )
        }

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"]
    )

    response = await client.aio.models.generate_content(

        model="gemini-2.5-flash",

        contents=build_user_prompt(state),

        config=types.GenerateContentConfig(

            system_instruction=CLERK_SYSTEM_PROMPT,

            response_mime_type="application/json",

            response_schema=ClerkPlan,

            temperature=0

        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response")

    plan = ClerkPlan.model_validate_json(response.text)

    plan_dict = plan.model_dump()

    direct_answer = plan.direct_answer.strip()

    if direct_answer:

        return {
            "plan": plan_dict,
            "final_answer": direct_answer
        }

    has_tool = any(
        plan_dict.get(key, "").strip()
        for key in TOOL_KEYS
    )

    if not has_tool:

        return {
            "plan": plan_dict,

            "final_answer": (
                "Unable to produce a verified answer. "
                "No suitable tool was selected."
            )
        }

    return {
        "plan": plan_dict,
        "final_answer": None
    }


# ============================================================
# 12. NODE B: TOOL EXECUTION
# ============================================================

async def node_b_tools(state: ClerkState) -> dict:

    plan = state.get("plan") or {}

    iteration = state["iteration"]

    previous_calls = {

        (record["tool"], record["input"])

        for record in state.get("tool_outputs", [])

        if not record["output"].startswith("[skipped_duplicate]")
    }

    new_records: list[ToolOutputRecord] = []

    for tool_name in TOOL_KEYS:

        argument = (
            plan.get(tool_name) or ""
        ).strip()

        if not argument:
            continue

        if (tool_name, argument) in previous_calls:

            new_records.append({

                "iteration": iteration,

                "tool": tool_name,

                "input": argument,

                "output": (
                    "[skipped_duplicate] "
                    "This exact tool input was already executed."
                )

            })

            continue

        tool_function = TOOL_REGISTRY[tool_name]

        try:

            result = await tool_function(argument)

        except Exception as exc:

            result = (
                f"[tool_error] "
                f"{type(exc).__name__}: {exc}"
            )

        new_records.append({

            "iteration": iteration,

            "tool": tool_name,

            "input": argument,

            "output": str(result)

        })

    return {

        "tool_outputs": new_records,

        "iteration": iteration + 1

    }


# ============================================================
# 13. CONDITIONAL ROUTER
# ============================================================

def route_after_a(
    state: ClerkState
) -> Literal["B", "end"]:

    # Stop if an answer already exists.
    if state.get("final_answer"):
        return "end"

    if state["iteration"] > state["max_iterations"]:
        return "end"

    plan = state.get("plan") or {}

    previous_calls = {

        (record["tool"], record["input"])

        for record in state.get("tool_outputs", [])

        if not record["output"].startswith("[skipped_duplicate]")

    }

    for tool_name in TOOL_KEYS:

        argument = (
            plan.get(tool_name) or ""
        ).strip()

        if argument and (tool_name, argument) not in previous_calls:

            return "B"

    # No new executable tools.
    return "end"


# ============================================================
# 14. BUILD LANGGRAPH
# ============================================================

builder = StateGraph(ClerkState)

builder.add_node("A", node_a_clerk)

builder.add_node("B", node_b_tools)

builder.add_edge(START, "A")

builder.add_conditional_edges(

    "A",

    route_after_a,

    {
        "B": "B",
        "end": END
    }

)

builder.add_edge("B", "A")

graph = builder.compile()


# ============================================================
# 15. FASTAPI LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    yield


app = FastAPI(

    title="Agentic Research Assistant",

    description="Gemini + LangGraph + Tavily + Wikipedia + Page Fetcher",

    lifespan=lifespan

)


# ============================================================
# 16. UPLOAD ATTACHMENT ENDPOINT
# ============================================================

@app.post("/upload")
async def upload_attachment(
    file: UploadFile = File(...)
):

    filename = Path(file.filename or "").name

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required"
        )

    if Path(filename).suffix.lower() not in {
        ".pdf", ".txt"
    }:

        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported"
        )

    content = await file.read()

    if len(content) > 10 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 10 MB"
        )

    destination = ATTACHMENT_DIR / filename

    destination.write_bytes(content)

    return {

        "message": "File uploaded successfully",

        "file_name": filename

    }


# ============================================================
# 17. MAIN RESEARCH ENDPOINT
# ============================================================

@app.post("/research")
async def research_endpoint(
    request: ResearchRequest
):

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    if (
        request.file_name
        and not (
            ATTACHMENT_DIR / Path(request.file_name).name
        ).is_file()
    ):

        raise HTTPException(
            status_code=404,
            detail="Attachment not found"
        )

    initial_state: ClerkState = {

        "question": request.question,

        "file_name": request.file_name,

        "tool_outputs": [],

        "plan": {},

        "final_answer": None,

        "iteration": 1,

        "max_iterations": request.max_iterations

    }

    try:

        final_state = await graph.ainvoke(

            initial_state,

            config={
                "recursion_limit": (
                    request.max_iterations * 2 + 5
                )
            }

        )

        return {

            "question": final_state["question"],

            "answer": final_state["final_answer"],

            "iterations": final_state["iteration"] - 1,

            "tool_history": final_state["tool_outputs"]

        }

    except Exception as exc:

        raise HTTPException(

            status_code=500,

            detail=f"Research failed: {str(exc)}"

        ) from exc


# ============================================================
# 18. HEALTH CHECK
# ============================================================

@app.get("/")
async def root():

    return {

        "status": "running",

        "service": "Agentic Research Assistant",

        "tools": list(TOOL_REGISTRY.keys())

    }
