import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
import os
from operator import add
import sys
import time
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from google import genai
from google.genai import types
from google.genai.errors import ServerError
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from tools.page_fetcher import fetch_page
from tools.tavily_search import search_tavily
from tools.wiki_search import search_wikipedia


# ---------------------------------------------------------------------------
# Console Logger Setup
# ---------------------------------------------------------------------------
def setup_logger(level: int = logging.DEBUG) -> logging.Logger:
    logger = logging.getLogger("gaia_orchestrator")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


log = setup_logger(logging.DEBUG)

MODEL_CHAIN = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]


def _preview(text: str, limit: int = 350) -> str:
    compact = text.replace("\n", "\\n")
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}... [+{len(compact) - limit} chars]"


# ---------------------------------------------------------------------------
# System Prompt & Schema
# ---------------------------------------------------------------------------
CLERK_SYSTEM_PROMPT = """You are a meticulous records and research clerk. Your job is to answer factual questions using ONLY verified evidence from your tools—never memory, estimation, or guesswork.

### YOUR TASK
Analyze the user's question, any attached file metadata, and any URLs or evidence already present in the context:
- **Path A (Direct Resolution — No External Facts Needed):** If the question can be solved with 100% certainty using pure logic, arithmetic, string/text manipulation, or information already explicitly provided in the prompt/context (requiring zero external lookup or file reading), populate `direct_answer` and leave all tool fields as `""`.
- **Path B (Tool Lookup Needed):** If the question requires any external facts, web/Wikipedia lookups, URL fetching, or reading an attached file, leave `direct_answer` as `""` and populate ONLY the tools that can be validly executed right now with known inputs.

### AVAILABLE TOOLS
1. `search_tool`: Web search engine (Tavily) for discovering relevant URLs, locating specific facts, and cross-referencing sources.
- Input format: A concise, keyword-focused search query string.
2. `wikipedia_tool`: Direct lookup for English Wikipedia articles (returns matching page titles, URLs, and short lead extracts).
- Input format: The exact canonical page title or concise topic on English Wikipedia (e.g., `"Mercedes Sosa"` or `"Mercedes Sosa discography"`), NOT a full sentence.
3. `page_fetcher_tool`: Full-page content reader (`fetch_page`) for extracting complete text, tables, or PDF content from a known web address. Use this when a Wikipedia lead extract or search snippet does not contain the full table/list needed.
- Input format: A valid, exact `http://` or `https://` URL. **CRITICAL:** Never guess or fabricate a URL. Leave this as `""` unless an exact URL is explicitly given in the question or already returned by a previous tool step.
4. `attachment_tool`: File reader and processor for files attached to or referenced by the question (e.g., spreadsheets, PDFs, images, audio, or code files).
- Input format: The exact filename or file path provided in the question metadata (e.g., `"7bd855d8-463d-4ed5-93ca-5fe35145f733.xlsx"`). **CRITICAL:** Leave this as `""` if no file is attached or named in the question metadata.

### STRICT RULES
1. **Never Use Parametric Memory for Facts**: Only populate `direct_answer` for self-contained logic, math, or text processing—never for trivia, dates, biographies, or world facts. If unsure, use a tool.
2. **No Invented Inputs**: Never invent URLs for `page_fetcher_tool` or filenames for `attachment_tool`.
3. **Prioritize Attachments When Present**: If the question references an attached file, populate `attachment_tool` with its exact filename/path first.
4. **Respect Source Constraints**: Incorporate any source constraints (e.g., "English Wikipedia", "2022 version", specific dates) into `search_tool` and target the exact entity title in `wikipedia_tool`.
5. **Output Format**: Return ONLY valid JSON matching the exact schema below—no markdown fences, no commentary, and no extra keys.

### PLAN TEMPLATE
{
"direct_answer": "",
"search_tool": "",
"wikipedia_tool": "",
"page_fetcher_tool": "",
"attachment_tool": ""
}
"""


class ClerkPlan(BaseModel):
    direct_answer: str = ""
    search_tool: str = ""
    wikipedia_tool: str = ""
    page_fetcher_tool: str = ""
    attachment_tool: str = ""


class ToolOutputRecord(TypedDict):
    iteration: int
    tool: str
    input: str
    output: str


class ClerkState(TypedDict):
    task_id: str
    question: str
    level: str
    file_name: str | None
    tool_outputs: Annotated[list[ToolOutputRecord], add]
    plan: dict[str, Any]
    final_answer: str | None
    iteration: int
    max_iterations: int


# ---------------------------------------------------------------------------
# Async Tool Adapters
# ---------------------------------------------------------------------------
async def run_search_tool(query: str) -> str:
    log.debug("  [tavily] Requesting search_tavily(query=%r, max_results=5, depth='advanced')", query)
    result = await search_tavily(
        query=query,
        max_results=5,
        search_depth="advanced",
        include_answer=True,
        include_raw_content=True,
        raw_content_max_chars=4000,
    )
    urls = [r.get("url", "") for r in result.get("results", [])]
    log.debug("  [tavily] Returned %d results | URLs=%s", len(urls), urls)
    return json.dumps(result, ensure_ascii=False)


async def run_wikipedia_tool(title_or_query: str) -> str:
    log.debug("  [wiki] Requesting search_wikipedia(query=%r, max_results=5, sentences=5)", title_or_query)
    response = await search_wikipedia(
        query=title_or_query,
        max_results=5,
        sentences=5,
    )
    hits = [(a.title, a.url) for a in response.results]
    log.debug("  [wiki] Returned %d articles | Hits=%s", len(hits), hits)
    return json.dumps(response.model_dump(), ensure_ascii=False)


async def run_page_fetcher_tool(url: str) -> str:
    log.debug("  [fetcher] Requesting fetch_page(url=%r, max_chars=25000)", url)
    result = await fetch_page(
        url=url,
        max_chars=25000,
    )
    log.debug(
        "  [fetcher] status=%s | doc_type=%s | chars=%s | truncated=%s",
        result.get("status_code"),
        result.get("doc_type"),
        result.get("char_count"),
        result.get("truncated"),
    )
    return json.dumps(result, ensure_ascii=False)


async def run_attachment_tool(file_name: str) -> str:
    log.warning("  [attachment] Stub invoked for file_name=%r", file_name)
    return (
        f"[attachment_tool_unimplemented] File '{file_name}' was requested, "
        "but multimodal/file attachment processing is not yet wired."
    )


TOOL_REGISTRY: dict[str, Callable[[str], Awaitable[str]]] = {
    "search_tool": run_search_tool,
    "wikipedia_tool": run_wikipedia_tool,
    "page_fetcher_tool": run_page_fetcher_tool,
    "attachment_tool": run_attachment_tool,
}

TOOL_KEYS = ("search_tool", "wikipedia_tool", "page_fetcher_tool", "attachment_tool")


def build_user_prompt(state: ClerkState) -> str:
    payload = {
        "iteration": state["iteration"],
        "max_iterations": state["max_iterations"],
        "task_id": state.get("task_id", ""),
        "question": state["question"],
        "file_name": state.get("file_name") or "",
        "tool_outputs": state.get("tool_outputs", []),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Gemini Retry + Model Fallback Helper
# ---------------------------------------------------------------------------
async def call_gemini_with_retry(
    client: genai.Client,
    user_prompt: str,
    max_retries_per_model: int = 3,
) -> tuple[ClerkPlan, str, float]:
    last_err: Exception | None = None
    t0 = time.perf_counter()

    for model_name in MODEL_CHAIN:
        for attempt in range(1, max_retries_per_model + 1):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=CLERK_SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=ClerkPlan,
                        temperature=0,
                    ),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
                plan = ClerkPlan.model_validate_json(response.text)
                return plan, model_name, elapsed_ms
            except ServerError as exc:
                last_err = exc
                wait_s = 2 ** attempt
                log.warning(
                    "[GEMINI RETRY] model=%s status=%s attempt=%d/%d -> sleeping %ds",
                    model_name,
                    exc.code,
                    attempt,
                    max_retries_per_model,
                    wait_s,
                )
                await asyncio.sleep(wait_s)

        log.warning(
            "[GEMINI FALLBACK] Exhausted retries for model=%s; trying next model.",
            model_name,
        )

    raise RuntimeError(f"All Gemini models failed after retries: {last_err}") from last_err


# ---------------------------------------------------------------------------
# Node A: Clerk Planner / Answer Node (Async)
# ---------------------------------------------------------------------------
async def node_a_clerk(state: ClerkState) -> dict[str, Any]:
    iteration = state["iteration"]
    max_iterations = state["max_iterations"]
    history_len = len(state.get("tool_outputs", []))

    log.info("=" * 72)
    log.info(
        "[NODE A — CLERK] Entering | iteration=%d/%d | prior_observations=%d",
        iteration,
        max_iterations,
        history_len,
    )

    if iteration > max_iterations:
        last_output = (
            state["tool_outputs"][-1]["output"]
            if state["tool_outputs"]
            else "Max iterations reached without an answer."
        )
        log.warning(
            "[NODE A — CLERK] Max iterations (%d) exceeded. Stopping with fallback.",
            max_iterations,
        )
        return {
            "plan": ClerkPlan().model_dump(),
            "final_answer": last_output,
        }

    user_prompt = build_user_prompt(state)
    log.debug(
        "[NODE A — CLERK] Prompt (%d chars): %s",
        len(user_prompt),
        _preview(user_prompt, 400),
    )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    plan, used_model, elapsed_ms = await call_gemini_with_retry(client, user_prompt)
    plan_dict = plan.model_dump()

    log.info(
        "[NODE A — CLERK] model=%s responded in %.1f ms | Plan: %s",
        used_model,
        elapsed_ms,
        json.dumps(plan_dict, ensure_ascii=False),
    )

    direct = plan.direct_answer.strip()
    if direct:
        log.info("[NODE A — CLERK] Path A chosen -> direct_answer=%r", direct)
        return {
            "plan": plan_dict,
            "final_answer": direct,
        }

    selected_tools = [k for k in TOOL_KEYS if (plan_dict.get(k) or "").strip()]
    if not selected_tools:
        fallback = (
            state["tool_outputs"][-1]["output"]
            if state["tool_outputs"]
            else "No tool selected and no direct answer returned."
        )
        log.warning(
            "[NODE A — CLERK] Empty plan (no direct_answer and no tools). Returning fallback."
        )
        return {
            "plan": plan_dict,
            "final_answer": fallback,
        }

    log.info("[NODE A — CLERK] Path B chosen -> queued tools=%s", selected_tools)
    return {
        "plan": plan_dict,
        "final_answer": None,
    }


# ---------------------------------------------------------------------------
# Node B: Async Tool Execution Node
# ---------------------------------------------------------------------------
async def node_b_tools(state: ClerkState) -> dict[str, Any]:
    plan = state.get("plan") or {}
    iteration = state["iteration"]
    prior_calls = {(rec["tool"], rec["input"]) for rec in state.get("tool_outputs", [])}
    new_records: list[ToolOutputRecord] = []

    log.info("-" * 72)
    log.info("[NODE B — TOOLS] Entering | executing plan for iteration=%d", iteration)

    for tool_name in TOOL_KEYS:
        arg = (plan.get(tool_name) or "").strip()
        if not arg:
            continue

        if (tool_name, arg) in prior_calls:
            log.warning(
                "[NODE B — TOOLS] Skipping duplicate call | tool=%s | input=%r",
                tool_name,
                arg,
            )
            new_records.append(
                {
                    "iteration": iteration,
                    "tool": tool_name,
                    "input": arg,
                    "output": "[skipped_duplicate] Already executed with identical input in an earlier iteration.",
                }
            )
            continue

        fn = TOOL_REGISTRY[tool_name]
        log.info("[NODE B — TOOLS] Calling %s(input=%r)...", tool_name, arg)
        t0 = time.perf_counter()
        try:
            result = await fn(arg)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            log.info(
                "[NODE B — TOOLS] %s succeeded in %.1f ms | output_len=%d | preview=%s",
                tool_name,
                elapsed_ms,
                len(str(result)),
                _preview(str(result), 300),
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            result = f"[tool_error] {type(exc).__name__}: {exc}"
            log.error(
                "[NODE B — TOOLS] %s FAILED in %.1f ms | error=%s",
                tool_name,
                elapsed_ms,
                result,
            )

        new_records.append(
            {
                "iteration": iteration,
                "tool": tool_name,
                "input": arg,
                "output": str(result),
            }
        )

    next_iter = iteration + 1
    log.info(
        "[NODE B — TOOLS] Exiting | appended %d record(s) | advancing iteration %d -> %d",
        len(new_records),
        iteration,
        next_iter,
    )
    return {
        "tool_outputs": new_records,
        "iteration": next_iter,
    }


# ---------------------------------------------------------------------------
# Conditional Router after Node A
# ---------------------------------------------------------------------------
def route_after_a(state: ClerkState) -> Literal["B", "end"]:
    if state.get("final_answer"):
        log.info("[ROUTER] A -> END (final_answer populated)")
        return "end"
    plan = state.get("plan") or {}
    has_tools = any((plan.get(k) or "").strip() for k in TOOL_KEYS)
    if has_tools and state["iteration"] <= state["max_iterations"]:
        log.info("[ROUTER] A -> B (tools scheduled for iteration %d)", state["iteration"])
        return "B"
    log.info(
        "[ROUTER] A -> END (has_tools=%s, iteration=%d, max_iterations=%d)",
        has_tools,
        state["iteration"],
        state["max_iterations"],
    )
    return "end"


# ---------------------------------------------------------------------------
# Compile 2-Node Cyclic Graph
# ---------------------------------------------------------------------------
builder = StateGraph(ClerkState)
builder.add_node("A", node_a_clerk)
builder.add_node("B", node_b_tools)

builder.add_edge(START, "A")
builder.add_conditional_edges("A", route_after_a, {"B": "B", "end": END})
builder.add_edge("B", "A")

graph = builder.compile()


def task_to_initial_state(task: dict[str, Any], max_iterations: int = 6) -> ClerkState:
    """Convert a raw benchmark task object into a fresh ClerkState."""
    raw_file = (task.get("file_name") or "").strip()
    state: ClerkState = {
        "task_id": str(task.get("task_id", "")),
        "question": str(task["question"]),
        "level": str(task.get("Level", "")),
        "file_name": raw_file or None,
        "tool_outputs": [],
        "plan": {},
        "final_answer": None,
        "iteration": 1,
        "max_iterations": max_iterations,
    }
    log.info("#" * 72)
    log.info(
        "[INIT] Starting task_id=%s | level=%s | file_name=%r",
        state["task_id"],
        state["level"],
        state["file_name"],
    )
    log.info("[INIT] Question: %s", state["question"])
    log.info("[INIT] max_iterations=%d", max_iterations)
    return state


async def run_task(task: dict[str, Any], max_iterations: int = 6) -> ClerkState:
    t0 = time.perf_counter()
    initial_state = task_to_initial_state(task, max_iterations=max_iterations)
    final_state = await graph.ainvoke(initial_state, config={"recursion_limit": 25})
    total_ms = (time.perf_counter() - t0) * 1000

    log.info("#" * 72)
    log.info(
        "[DONE] task_id=%s | total_time=%.1f ms | final_iteration=%d | total_tool_records=%d",
        final_state["task_id"],
        total_ms,
        final_state["iteration"],
        len(final_state["tool_outputs"]),
    )
    log.info("[DONE] Final Answer: %r", final_state["final_answer"])
    return final_state


if __name__ == "__main__":
    TEST_TASK = {
        "task_id": "8e867cd7-cff9-4e6c-867a-ff5ddc2550be",
        "question": "How many studio albums were published by Mercedes Sosa between 2000 and 2009 (included)? You can use the latest 2022 version of english wikipedia.",
        "Level": "1",
        "file_name": "",
    }

    final_state = asyncio.run(run_task(TEST_TASK))

    print("\n=== TASK ID ===")
    print(final_state["task_id"])
    print("\n=== FINAL ANSWER ===")
    print(final_state["final_answer"])
    print("\n=== CUMULATIVE TOOL OUTPUTS ===")
    print(json.dumps(final_state["tool_outputs"], indent=2, ensure_ascii=False))