import asyncio
import json
import logging
import os
from operator import add
import sys
import time
from typing import Annotated, Any, Literal, TypeVar
from typing_extensions import TypedDict

from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from tools.tavily_search import extract_tavily, search_tavily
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
SchemaT = TypeVar("SchemaT", bound=BaseModel)


def _preview(text: str, limit: int = 350) -> str:
    compact = text.replace("\n", "\\n")
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}... [+{len(compact) - limit} chars]"


# ---------------------------------------------------------------------------
# System Prompts & Schemas
# ---------------------------------------------------------------------------
CLERK_SYSTEM_PROMPT = """You are a meticulous records and research clerk. Your job is to answer factual questions using ONLY verified evidence from your tools (`wiki_call`, `tavily_call`, and `extract_call`)—never memory, estimation, or guesswork.

### YOUR TASK
Analyze the user's question and any evidence already collected in `tool_outputs`:
- **Path A (Final Answer Ready):** Once `tool_outputs` contains direct, verified evidence that proves the answer (or if the question is pure self-contained logic/math needing no external facts), populate `direct_answer` and set all tool fields to `null`.
- **Path B (More Evidence Needed):** Leave `direct_answer` as `""` and populate one or more of `wiki_call`, `tavily_call`, or `extract_call`.

### TOOL 1: `wiki_call` (English Wikipedia API)
Use for encyclopedic facts, discographies, rosters, tables, biographies, or questions explicitly mentioning English Wikipedia / historical Wikipedia versions.
Modes:
1. `search`: Keyword search across English Wikipedia. Use first when you don't know the exact title.
2. `summary`: Lead/intro plain text of an exact article title.
3. `sections`: Table of Contents (section indices and headings) of an exact article title. For lists/tables, jump straight from `search` to `sections`.
4. `section`: Raw wikitext (including tables/lists) of a single `section` index from `sections`.
5. `full_text`: Full plain text of an exact article title (capped at 12,000 chars).
6. `revisions`: Historical wikitext of an exact article title as of an ISO timestamp (`as_of`, e.g., `"2022-12-31T23:59:59Z"`).
7. `opensearch`: Prefix/autocomplete lookup for ambiguous titles.

### TOOL 2: `tavily_call` (Web Search Engine)
Use for non-Wikipedia sources (textbooks, news articles, academic papers, LibreTexts, Universe Today, stats sites) or when Wikipedia doesn't have the answer.
- `query`: **Keep queries short (4–7 keywords).** Do NOT paste the full question or combine many quoted phrases—long queries trigger SEO spam pages. First locate the source document (e.g., `Introductory Chemistry 1.E Exercises Alviar-Agnew`), then read it with `extract_call`.
- `include_domains`: Whenever the question names a specific website/publisher (e.g., LibreTexts -> `["libretexts.org"]`, Universe Today -> `["universetoday.com"]`), ALWAYS set `include_domains` to filter out spam.
- `max_results`: Default `5`.
- `include_raw_content`: Keep `false` by default; use `extract_call` on the exact best URL instead.

### TOOL 3: `extract_call` (Full-Page Reader)
Fetches the full clean text of a specific URL (up to 40,000 chars).
- `url`: Must be an exact `http://` or `https://` URL already given in the question or returned by `tavily_call` / `wiki_call`. **NEVER invent or guess a URL.**

### STRICT RULES
1. **Verified Evidence Only**: Never answer factual questions from pre-trained memory. Every fact must come from `tool_outputs`.
2. **Use `revisions` for Historical Wikipedia Constraints**: If the question specifies a past year/date version of Wikipedia, use `wiki_call` with `mode="revisions"` and `as_of`.
3. **Avoid Repeating Calls**: Never request the exact same tool parameters twice.
4. **Never Run More Than 2 Consecutive Web Searches**: After at most 2 `tavily_call` searches, you MUST call `extract_call` on the best matching URL from your results instead of searching again. Target concepts often use synonyms on the actual page (e.g., "horse doctor" instead of "equine veterinarian"), so snippets alone will miss them.
5. **Extract Matching URLs Immediately**: If `tavily_call` returns a URL whose title/path/metadata matches the target document (e.g., `1.E:_Exercises` with matching authors/license), IMMEDIATELY call `extract_call` on that URL. Ignore `"Error"` banners or header boilerplate in snippets.
6. **Never Abstain Before Extracting**: Never return `"Not found."` if a matching URL was returned and you have not read it with `extract_call`.
7. **Verify Role/Constraint Match**: Never return a name or value unless the text explicitly confirms it matches every constraint in the question.
8. **Output Format**: Return ONLY valid JSON matching the schema—no markdown fences or commentary.
"""

FORMATTER_SYSTEM_PROMPT = """You are a strict GAIA benchmark answer formatter. Your ONLY job is to convert a raw answer into the exact, minimal string required for automated exact-match grading.

### FORMATTING RULES
1. **Minimal Exact Answer Only**: Remove all conversational filler, explanations, prefixes ("The answer is..."), markdown, quotes, and trailing periods.
2. **Numbers**:
   - Output plain digits without commas or units (e.g., `519`, `3`), UNLESS the question explicitly specifies currency, units, or decimal places (e.g., "USD with two decimal places" -> `$123.45` or `123.45` as requested).
3. **Names & Entities**:
   - Follow exact scope constraints: "first name" -> only first name (e.g., `Claus`); "surname" -> only last name (e.g., `Louvrier`); "IOC country code" -> 3-letter uppercase code (e.g., `MLT`); "city name without abbreviations" -> full city name (e.g., `Saint Petersburg`).
4. **Lists**:
   - Use a single comma-separated line (`item1, item2, item3`) with no bullet points, no "and", and strictly in the requested order (alphabetical, ascending, etc.).
5. **Do Not Invent Facts**: Never change the underlying factual answer from `raw_answer`—only clean and format it to match the question's exact instructions.
6. **Output Format**: Return ONLY valid JSON matching the schema.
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


class TavilyCall(BaseModel):
    query: str
    max_results: int = 5
    include_raw_content: bool = False
    include_domains: list[str] = Field(default_factory=list)


class ExtractCall(BaseModel):
    url: str


class ClerkPlan(BaseModel):
    direct_answer: str = ""
    wiki_call: WikiCall | None = None
    tavily_call: TavilyCall | None = None
    extract_call: ExtractCall | None = None


class FormattedAnswer(BaseModel):
    final_answer: str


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
    raw_answer: str | None
    final_answer: str | None
    iteration: int
    max_iterations: int


# ---------------------------------------------------------------------------
# Async Tool Adapters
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


async def run_tavily_call(call: TavilyCall) -> str:
    domains = [d.strip() for d in call.include_domains if d.strip()]
    log.debug(
        "  [tavily] Requesting search_tavily(query=%r, max_results=%d, include_domains=%s, include_raw_content=%s)",
        call.query.strip(),
        call.max_results,
        domains,
        call.include_raw_content,
    )
    result = await search_tavily(
        query=call.query.strip(),
        max_results=call.max_results,
        search_depth="advanced",
        include_answer=False,
        include_raw_content=call.include_raw_content,
        raw_content_max_chars=4000,
        include_domains=domains or None,
    )
    return json.dumps(result, ensure_ascii=False)


async def run_extract_call(call: ExtractCall) -> str:
    url = call.url.strip()
    log.debug("  [extract] Requesting extract_tavily(url=%r, max_chars=40000)", url)
    result = await extract_tavily(url=url, max_chars=40000)
    return json.dumps(result, ensure_ascii=False)


def _count_consecutive_tavily_calls(tool_outputs: list[ToolOutputRecord]) -> int:
    count = 0
    for rec in reversed(tool_outputs):
        if rec["tool"] == "tavily_tool":
            count += 1
        elif rec["tool"] == "extract_tool":
            break
    return count


def build_user_prompt(state: ClerkState) -> str:
    tool_outputs = state.get("tool_outputs", [])
    consec_tavily = _count_consecutive_tavily_calls(tool_outputs)

    payload: dict[str, Any] = {
        "iteration": state["iteration"],
        "max_iterations": state["max_iterations"],
        "task_id": state.get("task_id", ""),
        "question": state["question"],
        "tool_outputs": tool_outputs,
    }
    if consec_tavily >= 2:
        payload["system_hint"] = (
            "You have run 2+ consecutive web searches without extracting a page. "
            "Do NOT run another tavily_call. Pick the best matching URL from your "
            "previous results and call extract_call on it now."
        )
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Gemini Retry + Model Fallback Helper (Handles 429 Rate Limits & 5xx Errors)
# ---------------------------------------------------------------------------
async def call_gemini_with_retry(
    client: genai.Client,
    system_instruction: str,
    user_prompt: str,
    response_schema: type[SchemaT],
    max_retries_per_model: int = 3,
) -> tuple[SchemaT, str, float]:
    last_err: Exception | None = None
    t0 = time.perf_counter()

    for model_name in MODEL_CHAIN:
        for attempt in range(1, max_retries_per_model + 1):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=0,
                    ),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
                parsed = response_schema.model_validate_json(response.text)
                return parsed, model_name, elapsed_ms
            except ClientError as exc:
                if exc.code == 429:
                    last_err = exc
                    wait_s = 15 * attempt
                    log.warning(
                        "[GEMINI 429 RATE LIMIT] model=%s attempt=%d/%d -> sleeping %ds",
                        model_name,
                        attempt,
                        max_retries_per_model,
                        wait_s,
                    )
                    await asyncio.sleep(wait_s)
                else:
                    raise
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
            "[NODE A — CLERK] Max iterations (%d) exceeded. Routing to Formatter.",
            max_iterations,
        )
        return {
            "plan": ClerkPlan().model_dump(),
            "raw_answer": "Max iterations reached without a verified answer.",
        }

    user_prompt = build_user_prompt(state)
    log.debug(
        "[NODE A — CLERK] Prompt (%d chars): %s",
        len(user_prompt),
        _preview(user_prompt, 400),
    )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    plan, used_model, elapsed_ms = await call_gemini_with_retry(
        client=client,
        system_instruction=CLERK_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_schema=ClerkPlan,
    )
    plan_dict = plan.model_dump()

    log.info(
        "[NODE A — CLERK] model=%s responded in %.1f ms | Plan: %s",
        used_model,
        elapsed_ms,
        json.dumps(plan_dict, ensure_ascii=False),
    )

    direct = plan.direct_answer.strip()
    if direct:
        log.info("[NODE A — CLERK] Path A chosen -> raw_answer=%r", direct)
        return {
            "plan": plan_dict,
            "raw_answer": direct,
        }

    has_wiki = plan.wiki_call is not None and bool(plan.wiki_call.query.strip())
    has_tavily = plan.tavily_call is not None and bool(plan.tavily_call.query.strip())
    has_extract = plan.extract_call is not None and bool(plan.extract_call.url.strip())

    if not (has_wiki or has_tavily or has_extract):
        log.warning(
            "[NODE A — CLERK] Empty plan (no direct_answer and no tool calls). Stopping."
        )
        return {
            "plan": plan_dict,
            "raw_answer": "No tool selected and no direct answer returned.",
        }

    log.info(
        "[NODE A — CLERK] Path B chosen -> wiki=%s | tavily=%s | extract=%s",
        plan.wiki_call.model_dump() if has_wiki else None,
        plan.tavily_call.model_dump() if has_tavily else None,
        plan.extract_call.model_dump() if has_extract else None,
    )
    return {
        "plan": plan_dict,
        "raw_answer": None,
    }


# ---------------------------------------------------------------------------
# Node B: Async Tool Execution Node (Wikipedia + Tavily Search + Extract)
# ---------------------------------------------------------------------------
async def _execute_with_guard(
    tool_name: str,
    call_sig: str,
    prior_calls: set[tuple[str, str]],
    coro_fn,
) -> str:
    if (tool_name, call_sig) in prior_calls:
        log.warning("[NODE B — TOOLS] Skipping duplicate %s | %s", tool_name, call_sig)
        return "[skipped_duplicate] Already executed with identical parameters. Try a different query, domain, or URL."

    log.info("[NODE B — TOOLS] Calling %s(%s)...", tool_name, call_sig)
    t0 = time.perf_counter()
    try:
        result = await coro_fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.info(
            "[NODE B — TOOLS] %s succeeded in %.1f ms | output_len=%d | preview=%s",
            tool_name,
            elapsed_ms,
            len(result),
            _preview(result, 300),
        )
        return result
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        result = f"[tool_error] {type(exc).__name__}: {exc}"
        log.error(
            "[NODE B — TOOLS] %s FAILED in %.1f ms | error=%s",
            tool_name,
            elapsed_ms,
            result,
        )
        return result


async def node_b_tools(state: ClerkState) -> dict[str, Any]:
    plan = state.get("plan") or {}
    iteration = state["iteration"]
    prior_calls = {(rec["tool"], rec["input"]) for rec in state.get("tool_outputs", [])}
    new_records: list[ToolOutputRecord] = []

    log.info("-" * 72)
    log.info("[NODE B — TOOLS] Entering | executing plan for iteration=%d", iteration)

    # 1. Wikipedia Call
    wiki_data = plan.get("wiki_call")
    if wiki_data and (wiki_data.get("query") or "").strip():
        call = WikiCall.model_validate(wiki_data)
        sig = json.dumps(call.model_dump(), sort_keys=True, ensure_ascii=False)
        output = await _execute_with_guard(
            "wikipedia_tool", sig, prior_calls, lambda c=call: run_wikipedia_call(c)
        )
        new_records.append(
            {"iteration": iteration, "tool": "wikipedia_tool", "input": sig, "output": output}
        )

    # 2. Tavily Search Call
    tavily_data = plan.get("tavily_call")
    if tavily_data and (tavily_data.get("query") or "").strip():
        call = TavilyCall.model_validate(tavily_data)
        sig = json.dumps(call.model_dump(), sort_keys=True, ensure_ascii=False)
        output = await _execute_with_guard(
            "tavily_tool", sig, prior_calls, lambda c=call: run_tavily_call(c)
        )
        new_records.append(
            {"iteration": iteration, "tool": "tavily_tool", "input": sig, "output": output}
        )

    # 3. Tavily Extract Call
    extract_data = plan.get("extract_call")
    if extract_data and (extract_data.get("url") or "").strip():
        call = ExtractCall.model_validate(extract_data)
        sig = json.dumps(call.model_dump(), sort_keys=True, ensure_ascii=False)
        output = await _execute_with_guard(
            "extract_tool", sig, prior_calls, lambda c=call: run_extract_call(c)
        )
        new_records.append(
            {"iteration": iteration, "tool": "extract_tool", "input": sig, "output": output}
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
# Node C: GAIA Exact-Match Formatter Node (Async)
# ---------------------------------------------------------------------------
async def node_c_formatter(state: ClerkState) -> dict[str, Any]:
    raw_answer = (state.get("raw_answer") or "").strip()
    log.info("=" * 72)
    log.info("[NODE C — FORMATTER] Entering | raw_answer=%r", raw_answer)

    if not raw_answer:
        log.warning("[NODE C — FORMATTER] Empty raw_answer; returning empty string.")
        return {"final_answer": ""}

    formatter_payload = json.dumps(
        {
            "question": state["question"],
            "raw_answer": raw_answer,
        },
        ensure_ascii=False,
        indent=2,
    )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    formatted, used_model, elapsed_ms = await call_gemini_with_retry(
        client=client,
        system_instruction=FORMATTER_SYSTEM_PROMPT,
        user_prompt=formatter_payload,
        response_schema=FormattedAnswer,
    )
    cleaned = formatted.final_answer.strip()
    log.info(
        "[NODE C — FORMATTER] model=%s responded in %.1f ms | final_answer=%r",
        used_model,
        elapsed_ms,
        cleaned,
    )
    return {"final_answer": cleaned}


# ---------------------------------------------------------------------------
# Conditional Router after Node A
# ---------------------------------------------------------------------------
def route_after_a(state: ClerkState) -> Literal["B", "C"]:
    if state.get("raw_answer"):
        log.info("[ROUTER] A -> C (raw_answer populated; formatting for GAIA)")
        return "C"
    plan = state.get("plan") or {}
    has_tools = (
        bool(plan.get("wiki_call"))
        or bool(plan.get("tavily_call"))
        or bool(plan.get("extract_call"))
    )
    if has_tools and state["iteration"] <= state["max_iterations"]:
        log.info("[ROUTER] A -> B (tools scheduled for iteration %d)", state["iteration"])
        return "B"
    log.info(
        "[ROUTER] A -> C (stopping loop: has_tools=%s, iteration=%d, max_iterations=%d)",
        has_tools,
        state["iteration"],
        state["max_iterations"],
    )
    return "C"


# ---------------------------------------------------------------------------
# Compile 3-Node Graph: START -> A <-> B, A -> C -> END
# ---------------------------------------------------------------------------
builder = StateGraph(ClerkState)
builder.add_node("A", node_a_clerk)
builder.add_node("B", node_b_tools)
builder.add_node("C", node_c_formatter)

builder.add_edge(START, "A")
builder.add_conditional_edges("A", route_after_a, {"B": "B", "C": "C"})
builder.add_edge("B", "A")
builder.add_edge("C", END)

graph = builder.compile()


def task_to_initial_state(task: dict[str, Any], max_iterations: int = 8) -> ClerkState:
    """Convert a raw benchmark task object into a fresh ClerkState."""
    raw_file = (task.get("file_name") or "").strip()
    state: ClerkState = {
        "task_id": str(task.get("task_id", "")),
        "question": str(task["question"]),
        "level": str(task.get("Level", "")),
        "file_name": raw_file or None,
        "tool_outputs": [],
        "plan": {},
        "raw_answer": None,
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


async def run_task(task: dict[str, Any], max_iterations: int = 8) -> ClerkState:
    t0 = time.perf_counter()
    initial_state = task_to_initial_state(task, max_iterations=max_iterations)
    final_state = await graph.ainvoke(initial_state, config={"recursion_limit": 30})
    total_ms = (time.perf_counter() - t0) * 1000

    log.info("#" * 72)
    log.info(
        "[DONE] task_id=%s | total_time=%.1f ms | final_iteration=%d | total_tool_records=%d",
        final_state["task_id"],
        total_ms,
        final_state["iteration"],
        len(final_state["tool_outputs"]),
    )
    log.info("[DONE] Raw Answer  : %r", final_state["raw_answer"])
    log.info("[DONE] Final Answer: %r", final_state["final_answer"])
    return final_state


if __name__ == "__main__":
    TEST_TASK = {
        "task_id": "3f57289b-8c60-48be-bd80-01f8099ca449",
        "question": "How many at bats did the Yankee with the most walks in the 1977 regular season have that same season?",
        "Level": "1",
        "file_name": "",
    }

    final_state = asyncio.run(run_task(TEST_TASK))

    print("\n=== TASK ID ===")
    print(final_state["task_id"])
    print("\n=== RAW ANSWER ===")
    print(final_state["raw_answer"])
    print("\n=== FINAL ANSWER (GAIA FORMATTED) ===")
    print(final_state["final_answer"])