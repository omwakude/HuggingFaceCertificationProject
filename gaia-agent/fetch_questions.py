import asyncio
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
import httpx

# Target endpoint for the Hugging Face Agents Course scoring questions
QUESTIONS_URL = "https://agents-course-unit4-scoring.hf.space/questions"
QUESTIONS_FILE = Path("data/questions.json")

# Initialize the FastAPI application instance
app = FastAPI(title="Questions Fetcher API")


def _write_json_file(file_path: Path, payload: object) -> None:
    """Create parent directories if missing and write JSON to disk."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


@app.get("/fetch-questions")
async def fetch_questions():
    """Fetch questions, log them, save them as JSON (creating the file if needed), and return them."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            response = await client.get(QUESTIONS_URL)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            print(f"[ERROR] Failed to fetch questions: {exc}")
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch questions from upstream API: {exc}",
            ) from exc

    # Parse JSON if possible; wrap plain text in a JSON-serializable object
    try:
        data = response.json()
        formatted_output = json.dumps(data, indent=2, ensure_ascii=False)
    except ValueError:
        data = {"raw_text": response.text}
        formatted_output = response.text

    # Save to disk without blocking the FastAPI event loop
    try:
        await asyncio.to_thread(_write_json_file, QUESTIONS_FILE, data)
    except OSError as exc:
        print(f"[ERROR] Failed to save questions to {QUESTIONS_FILE}: {exc}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save questions to disk: {exc}",
        ) from exc

    print("=== Fetched Questions ===")
    print(formatted_output)
    print("=========================")

    return {
        "source": QUESTIONS_URL,
        "saved_to": str(QUESTIONS_FILE),
        "status_code": response.status_code,
        "data": data,
    }