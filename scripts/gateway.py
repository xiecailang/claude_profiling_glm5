import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import AsyncGenerator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
import uvicorn

app = FastAPI()

BASE_DIR = Path(__file__).parent.parent

def load_settings():
    settings_path = BASE_DIR / ".claude" / "settings.local.json"
    with open(settings_path) as f:
        settings = json.load(f)
    env = settings.get("env", {})
    return {
        "base_url": env.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
        "auth_token": env.get("ANTHROPIC_AUTH_TOKEN", ""),
    }

SETTINGS = load_settings()

def get_log_path():
    return BASE_DIR / "output" / "gateway_org_log.jsonl"

def log_entry(log_type: str, request_id: str, body, sequence: int = None):
    log_path = get_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now().isoformat(),
        "type": log_type,
        "request_id": request_id,
        "body": body
    }
    if sequence is not None:
        entry["sequence"] = sequence
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")

async def stream_anthropic_response(response: httpx.Response, request_id: str) -> AsyncGenerator[str, None]:
    sequence = 0
    async for line in response.aiter_lines():
        if not line:
            continue
        # Log response data with request_id and sequence
        if line.startswith("data:") or line.startswith("data: "):
            data_str = line[5:] if line.startswith("data:") else line[6:]
            try:
                data = json.loads(data_str)
                # Normalize message_delta usage format - remove extra fields
                if data.get("type") == "message_delta" and "usage" in data:
                    usage = data["usage"]
                    data["usage"] = {"output_tokens": usage.get("output_tokens", 0)}
                    line = "data:" + json.dumps(data)
                sequence += 1
                log_entry("response", request_id, data, sequence)
            except json.JSONDecodeError:
                pass
        # Add double newline after data lines
        if line.startswith("data:") or line.startswith("data: "):
            yield line + "\n\n"
        else:
            yield line + "\n"

@app.post("/v1/messages")
async def messages_endpoint(request: Request):
    request_id = str(uuid.uuid4())[:8]  # Short ID for readability
    body = await request.json()
    log_entry("request", request_id, body, 0)

    upstream_url = SETTINGS["base_url"].rstrip("/")
    upstream_url = upstream_url + "/v1/messages"

    # Forward headers from original request
    headers = {}
    for key, value in request.headers.items():
        if key.lower() in ["content-type", "anthropic-version", "x-api-key", "anthropic-beta"]:
            headers[key] = value
    headers["x-api-key"] = SETTINGS["auth_token"]
    if "anthropic-version" not in headers:
        headers["anthropic-version"] = "2023-06-01"

    if "stream" not in body:
        body["stream"] = True

    async with httpx.AsyncClient(timeout=600.0) as client:
        response = await client.post(
            upstream_url,
            json=body,
            headers=headers,
        )

        if response.status_code != 200:
            error_body = response.text
            log_entry("error", request_id, {"status_code": response.status_code, "body": error_body})
            return Response(content=error_body, status_code=response.status_code, media_type="application/json")

        return StreamingResponse(
            stream_anthropic_response(response, request_id),
            media_type="text/event-stream",
        )

@app.head("/")
async def head_root():
    return Response(status_code=200)

@app.get("/health")
async def health():
    return {"status": "ok"}

def main():
    uvicorn.run(app, host="127.0.0.1", port=8080)

if __name__ == "__main__":
    main()