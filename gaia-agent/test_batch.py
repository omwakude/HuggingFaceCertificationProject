import asyncio
import json
import time
import httpx
from orchestrator_agent import run_task

API_URL = "https://agents-course-unit4-scoring.hf.space/questions"
SKIP_ATTACHMENTS = True  # Set False to run all 20 including .mp3/.png/.py/.xlsx
MAX_ITERATIONS = 8
DELAY_BETWEEN_TASKS_S = 5  # Keeps requests under Gemini free-tier RPM
OUTPUT_FILE = "test_results.json"

FAILURE_MARKERS = (
    "",
    "not found.",
    "not found",
    "max iterations reached without a verified answer.",
    "no tool selected and no direct answer returned.",
)


def classify_answer(ans: str) -> str:
    cleaned = ans.strip().lower()
    if cleaned in FAILURE_MARKERS or cleaned.startswith("error:"):
        return "NO_ANSWER"
    return "ANSWERED"


async def main():
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.get(API_URL)
        resp.raise_for_status()
        questions = resp.json()

    print(f"Fetched {len(questions)} questions from Hugging Face.\n")

    results = []
    counts = {"ANSWERED": 0, "NO_ANSWER": 0, "SKIPPED": 0, "ERROR": 0}
    total_start = time.perf_counter()

    for i, task in enumerate(questions, start=1):
        task_id = task["task_id"]
        file_name = (task.get("file_name") or "").strip()
        question_preview = task["question"].replace("\n", " ")[:70]

        if SKIP_ATTACHMENTS and file_name:
            print(f"[{i:02d}/20] SKIPPED (file={file_name}) | {task_id}")
            counts["SKIPPED"] += 1
            results.append(
                {
                    "index": i,
                    "task_id": task_id,
                    "status": "SKIPPED",
                    "file_name": file_name,
                    "question": task["question"],
                    "raw_answer": "",
                    "final_answer": "",
                    "iterations": 0,
                    "elapsed_s": 0.0,
                }
            )
            continue

        print(f"\n[{i:02d}/20] RUNNING {task_id} | {question_preview}...")
        t0 = time.perf_counter()
        try:
            state = await run_task(task, max_iterations=MAX_ITERATIONS)
            elapsed_s = round(time.perf_counter() - t0, 2)
            raw_ans = (state.get("raw_answer") or "").strip()
            final_ans = (state.get("final_answer") or "").strip()
            iters = state.get("iteration", 0)
            status = classify_answer(final_ans)
            counts[status] += 1
        except Exception as exc:
            elapsed_s = round(time.perf_counter() - t0, 2)
            raw_ans = f"ERROR: {type(exc).__name__}: {exc}"
            final_ans = ""
            iters = 0
            status = "ERROR"
            counts["ERROR"] += 1

        print(
            f"[{i:02d}/20] {status} ({elapsed_s}s, iter={iters}) -> "
            f"{repr(final_ans) if status != 'ERROR' else raw_ans}"
        )
        results.append(
            {
                "index": i,
                "task_id": task_id,
                "status": status,
                "file_name": file_name,
                "question": task["question"],
                "raw_answer": raw_ans,
                "final_answer": final_ans,
                "iterations": iters,
                "elapsed_s": elapsed_s,
            }
        )

        if i < len(questions):
            await asyncio.sleep(DELAY_BETWEEN_TASKS_S)

    total_s = round(time.perf_counter() - total_start, 2)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"DRY-RUN COMPLETE in {total_s}s | Saved to {OUTPUT_FILE}")
    print(
        f"ANSWERED: {counts['ANSWERED']} | NO_ANSWER: {counts['NO_ANSWER']} | "
        f"SKIPPED: {counts['SKIPPED']} | ERROR: {counts['ERROR']}"
    )
    print("=" * 80)
    for r in results:
        print(
            f"[{r['index']:02d}] {r['status']:<9} | {r['task_id'][:8]} | "
            f"{r['elapsed_s']:>5.1f}s | {r['final_answer']!r}"
        )


if __name__ == "__main__":
    asyncio.run(main())