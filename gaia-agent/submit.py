import asyncio
import json
import httpx
from orchestrator_agent import run_task

API_URL = "https://agents-course-unit4-scoring.hf.space"
USERNAME = "omwakude"
AGENT_CODE = "https://huggingface.co/spaces/omwakude/YOUR_SPACE_NAME/tree/main"


async def main():
    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Fetch the 20 official GAIA Level 1 questions
        resp = await client.get(f"{API_URL}/questions")
        resp.raise_for_status()
        questions = resp.json()
        print(f"Fetched {len(questions)} questions.")

    answers = []
    for i, task in enumerate(questions, start=1):
        task_id = task["task_id"]
        print(f"\n[{i}/{len(questions)}] Running task_id={task_id}...")
        try:
            result = await run_task(task, max_iterations=8)
            ans = (result.get("final_answer") or "").strip()
        except Exception as exc:
            print(f"  ERROR on {task_id}: {exc}")
            ans = ""

        print(f"  -> Submitted Answer: {ans!r}")
        answers.append({
            "task_id": task_id,
            "submitted_answer": ans,
        })

    # Save a local backup before submitting
    with open("submission_answers.json", "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2, ensure_ascii=False)

    # 2. Submit to Hugging Face Scoring API
    payload = {
        "username": USERNAME,
        "agent_code": AGENT_CODE,
        "answers": answers,
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        sub_resp = await client.post(f"{API_URL}/submit", json=payload)
        print("\n=== SUBMISSION RESPONSE ===")
        print("Status:", sub_resp.status_code)
        print(sub_resp.text)


if __name__ == "__main__":
    asyncio.run(main())