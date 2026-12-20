import asyncio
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

from tools.wiki_search import query_wikipedia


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
CLERK_SYSTEM_PROMPT = """You are a meticulous records and research clerk. Your job is to answer factual questions using ONLY verified evidence from English Wikipedia via `wiki_call`—never memory, estimation, or guesswork.

### YOUR TASK
Analyze the user's question and any Wikipedia evidence already collected in `tool_outputs`:
- **Path A (Final Answer Ready):** Once `tool_outputs` contains direct, verified Wikipedia evidence that proves the answer (or if the question is pure self-contained logic/math needing no external facts), populate `direct_answer` and set `wiki_call` to `null`.
- **Path B (More Wikipedia Evidence Needed):** Leave `direct_answer` as `""` and populate `wiki_call` with the next best Wikipedia lookup.

### AVAILABLE `wiki_call` MODES
1. `search`: Keyword search across English Wikipedia. Use this first when you don't know the exact article title.
   - `query`: Concise keywords (e.g., `"Mercedes Sosa discography"`).
2. `summary`: Fetches the lead/intro plain text of an exact article title.
   - `query`: Exact Wikipedia page title.
3. `sections`: Fetches the Table of Contents (section indices and headings) of an exact article title. Use this before reading long articles or tables.
   - `query`: Exact Wikipedia page title.
4. `section`: Fetches the raw wikitext (including tables/lists) of a single section index returned by `sections`.
   - `query`: Exact Wikipedia page title.
   - `section`: Section index string (e.g., `"5"`).
5. `full_text`: Fetches full plain text of an exact article title (capped at 12,000 chars).
   - `query`: Exact Wikipedia page title.
6. `revisions`: Fetches the historical wikitext of an exact article title as of a specific ISO timestamp (e.g., `"2022-12-31T23:59:59Z"`). Use this whenever the question specifies a past year/date version of Wikipedia.
   - `query`: Exact Wikipedia page title.
   - `as_of`: ISO 8601 UTC timestamp string.
7. `opensearch`: Prefix/autocomplete lookup for ambiguous titles.

### STRICT RULES
1. **Wikipedia Only**: Never answer factual questions from pre-trained memory. Every fact must come from `tool_outputs`.
2. **Use `revisions` for Historical Constraints**: If the question says "latest 2022 version of English Wikipedia", use `mode="revisions"` with `as_of="2022-12-31T23:59:59Z"`.
3. **Avoid Repeating Calls**: Never request the exact same `wiki_call` parameters twice. If a lookup didn't have the answer, try a different article title, section, or mode.
4. **Abstain if Missing**: If Wikipedia clearly does not contain the answer after thorough searching, set `direct_answer` to `"Not found on Wikipedia."` and `wiki_call` to `null`.
5. **Output Format**: Return ONLY valid JSON matching the schema—no markdown fences or commentary.
"""

WikiMode = Literal[
    "search",
    "summary",
    "full_text",
    "sections",
    "section",
    "revisions",
    "opensearch",
]


class WikiCall(BaseModel):
    mode: WikiMode
    query: str
    limit: int = 5
    section: str = ""
    as_of: str = ""


class ClerkPlan(BaseModel):
    direct_answer: str = ""
    wiki_call: WikiCall | None = None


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
# Async Wikipedia Adapter
# ---------------------------------------------------------------------------
async def run_wikipedia_call(call: WikiCall) -> str:
    kwargs: dict[str, Any] = {
        "query": call.query.strip(),
        "mode": call.mode,
        "limit": call.limit,
    }
    if call.section.strip():
        kwargs["section"] = call.section.strip()
    if call.as_of.strip():
        kwargs["as_of"] = call.as_of.strip()

    log.debug("  [wiki] Requesting query_wikipedia(%s)", kwargs)
    result = await query_wikipedia(**kwargs)
    if result is None:
        return json.dumps({"mode": call.mode, "query": call.query, "result": None})
    return json.dumps(result, ensure_ascii=False)


def build_user_prompt(state: ClerkState) -> str:
    payload = {
        "iteration": state["iteration"],
        "max_iterations": state["max_iterations"],
        "task_id": state.get("task_id", ""),
        "question": state["question"],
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
        log.warning(
            "[NODE A — CLERK] Max iterations (%d) exceeded. Stopping.",
            max_iterations,
        )
        return {
            "plan": ClerkPlan().model_dump(),
            "final_answer": "Max iterations reached without a verified Wikipedia answer.",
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

    if plan.wiki_call is None or not plan.wiki_call.query.strip():
        log.warning(
            "[NODE A — CLERK] Empty plan (no direct_answer and no wiki_call). Stopping."
        )
        return {
            "plan": plan_dict,
            "final_answer": "No Wikipedia lookup selected and no direct answer returned.",
        }

    log.info(
        "[NODE A — CLERK] Path B chosen -> wiki_call=%s",
        plan.wiki_call.model_dump(),
    )
    return {
        "plan": plan_dict,
        "final_answer": None,
    }


# ---------------------------------------------------------------------------
# Node B: Async Wikipedia Tool Execution Node
# ---------------------------------------------------------------------------
async def node_b_tools(state: ClerkState) -> dict[str, Any]:
    plan = state.get("plan") or {}
    iteration = state["iteration"]
    wiki_call_data = plan.get("wiki_call")
    new_records: list[ToolOutputRecord] = []

    log.info("-" * 72)
    log.info("[NODE B — TOOLS] Entering | executing wiki_call for iteration=%d", iteration)

    if wiki_call_data:
        call = WikiCall.model_validate(wiki_call_data)
        call_signature = json.dumps(call.model_dump(), sort_keys=True, ensure_ascii=False)
        prior_calls = {(rec["tool"], rec["input"]) for rec in state.get("tool_outputs", [])}

        if ("wikipedia_tool", call_signature) in prior_calls:
            log.warning("[NODE B — TOOLS] Skipping duplicate wiki_call | %s", call_signature)
            result = "[skipped_duplicate] Already executed with identical parameters. Try a different mode, section, or title."
        else:
            log.info("[NODE B — TOOLS] Calling wikipedia_tool(%s)...", call_signature)
            t0 = time.perf_counter()
            try:
                result = await run_wikipedia_call(call)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                log.info(
                    "[NODE B — TOOLS] wikipedia_tool succeeded in %.1f ms | output_len=%d | preview=%s",
                    elapsed_ms,
                    len(result),
                    _preview(result, 300),
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                result = f"[tool_error] {type(exc).__name__}: {exc}"
                log.error(
                    "[NODE B — TOOLS] wikipedia_tool FAILED in %.1f ms | error=%s",
                    elapsed_ms,
                    result,
                )

        new_records.append(
            {
                "iteration": iteration,
                "tool": "wikipedia_tool",
                "input": call_signature,
                "output": result,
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
    has_wiki_call = bool(plan.get("wiki_call"))
    if has_wiki_call and state["iteration"] <= state["max_iterations"]:
        log.info("[ROUTER] A -> B (wiki_call scheduled for iteration %d)", state["iteration"])
        return "B"
    log.info(
        "[ROUTER] A -> END (has_wiki_call=%s, iteration=%d, max_iterations=%d)",
        has_wiki_call,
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
        "question": "What is the first name of the only Malko Competition recipient from the 20th Century (after 1977) whose nationality on record is a country that no longer exists?",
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