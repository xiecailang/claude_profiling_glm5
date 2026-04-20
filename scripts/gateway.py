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

    gateway_config = settings.get("gateway", {})
    default_model = gateway_config.get("default_model", "claude-sonnet-4-6")
    models = gateway_config.get("models", {})

    # Get upstream config from default model
    model_config = models.get(default_model, {})
    return {
        "api_base": model_config.get("api_base", "http://localhost:9000/v1"),
        "api_key": model_config.get("api_key", ""),
        "backend_model": model_config.get("backend_model", "glm-5"),
        "server_port": gateway_config.get("server_port", 8080),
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

def convert_anthropic_to_openai(anthropic_body: dict, backend_model: str) -> dict:
    """Convert Anthropic v1/messages format to OpenAI v1/chat/completions format."""

    messages = []

    # Add system messages
    system = anthropic_body.get("system", [])
    if isinstance(system, str):
        messages.append({"role": "system", "content": system})
    elif isinstance(system, list):
        for s in system:
            if isinstance(s, dict) and s.get("type") == "text":
                messages.append({"role": "system", "content": s.get("text", "")})

    # Add user/assistant messages
    for msg in anthropic_body.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content", [])

        if isinstance(content, str):
            messages.append({"role": role, "content": content})
        elif isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif part.get("type") == "tool_result":
                        # Tool results become assistant messages with tool content
                        tool_use_id = part.get("tool_use_id", "")
                        tool_content = part.get("content", "")
                        if isinstance(tool_content, list):
                            # Extract text from tool result content
                            tool_text = ""
                            for tc in tool_content:
                                if isinstance(tc, dict) and tc.get("type") == "text":
                                    tool_text += tc.get("text", "")
                            tool_content = tool_text
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_use_id,
                            "content": str(tool_content)
                        })
            if text_parts:
                messages.append({"role": role, "content": "".join(text_parts)})

    # Build OpenAI request
    openai_body = {
        "model": backend_model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    # Map max_tokens to max_completion_tokens
    if "max_tokens" in anthropic_body:
        openai_body["max_completion_tokens"] = anthropic_body["max_tokens"]

    return openai_body

def generate_anthropic_event_id():
    return f"event_{uuid.uuid4().hex[:24]}"

async def stream_openai_to_anthropic(response: httpx.Response, request_id: str, anthropic_model: str) -> AsyncGenerator[str, None]:
    """Convert OpenAI SSE stream to Anthropic SSE format."""

    sequence = 0
    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    content_block_id = f"toolu_tool-{uuid.uuid4().hex[:24]}"

    # Send message_start
    message_start = {
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": anthropic_model,
            "stop_reason": None,
            "usage": {"input_tokens": 0}
        }
    }
    sequence += 1
    log_entry("response", request_id, message_start, sequence)
    yield f"event: message_start\ndata: {json.dumps(message_start)}\n\n"

    # Track content blocks
    text_block_index = 0
    tool_block_index = 1
    input_tokens = 0
    output_tokens = 0

    async for line in response.aiter_lines():
        if not line:
            continue

        if line.startswith("data: ") or line.startswith("data:"):
            data_str = line[6:] if line.startswith("data: ") else line[5:]

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            # Log the raw OpenAI response
            sequence += 1
            log_entry("response", request_id, data, sequence)

            # Handle different OpenAI chunk types
            choices = data.get("choices", [])
            for choice in choices:
                delta = choice.get("delta", {})

                # Content delta
                if "content" in delta and delta["content"]:
                    # Start content block if needed
                    if text_block_index == 0:
                        content_block_start = {
                            "type": "content_block_start",
                            "index": text_block_index,
                            "content_block": {
                                "type": "text",
                                "text": ""
                            }
                        }
                        sequence += 1
                        log_entry("response", request_id, content_block_start, sequence)
                        yield f"event: content_block_start\ndata: {json.dumps(content_block_start)}\n\n"

                    # Send text delta
                    text_delta = {
                        "type": "content_block_delta",
                        "index": text_block_index,
                        "delta": {
                            "type": "text_delta",
                            "text": delta["content"]
                        }
                    }
                    sequence += 1
                    log_entry("response", request_id, text_delta, sequence)
                    yield f"event: content_block_delta\ndata: {json.dumps(text_delta)}\n\n"

                # Tool call delta
                tool_calls = delta.get("tool_calls", [])
                for tc in tool_calls:
                    tc_id = tc.get("id", "")
                    tc_function = tc.get("function", {})
                    tc_name = tc_function.get("name", "")
                    tc_args = tc_function.get("arguments", "")

                    # Tool call start
                    if tc_id:
                        tool_block_start = {
                            "type": "content_block_start",
                            "index": tool_block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc_id,
                                "name": tc_name,
                                "input": {}
                            }
                        }
                        sequence += 1
                        log_entry("response", request_id, tool_block_start, sequence)
                        yield f"event: content_block_start\ndata: {json.dumps(tool_block_start)}\n\n"

                    # Tool input delta
                    if tc_args:
                        tool_input_delta = {
                            "type": "content_block_delta",
                            "index": tool_block_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": tc_args
                            }
                        }
                        sequence += 1
                        log_entry("response", request_id, tool_input_delta, sequence)
                        yield f"event: content_block_delta\ndata: {json.dumps(tool_input_delta)}\n\n"

            # Handle usage
            usage = data.get("usage", {})
            if usage:
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)

            # Handle finish
            finish_reason = data.get("choices", [{}])[0].get("finish_reason")
            if finish_reason:
                # Stop content blocks
                if text_block_index >= 0:
                    text_stop = {
                        "type": "content_block_stop",
                        "index": text_block_index
                    }
                    sequence += 1
                    log_entry("response", request_id, text_stop, sequence)
                    yield f"event: content_block_stop\ndata: {json.dumps(text_stop)}\n\n"

                # Stop tool blocks
                if tool_block_index > 1:
                    tool_stop = {
                        "type": "content_block_stop",
                        "index": tool_block_index
                    }
                    sequence += 1
                    log_entry("response", request_id, tool_stop, sequence)
                    yield f"event: content_block_stop\ndata: {json.dumps(tool_stop)}\n\n"

                # Message delta with usage
                message_delta = {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": "tool_use" if finish_reason == "tool_calls" else "end_turn"
                    },
                    "usage": {
                        "output_tokens": output_tokens
                    }
                }
                sequence += 1
                log_entry("response", request_id, message_delta, sequence)
                yield f"event: message_delta\ndata: {json.dumps(message_delta)}\n\n"

                # Message stop
                message_stop = {
                    "type": "message_stop"
                }
                sequence += 1
                log_entry("response", request_id, message_stop, sequence)
                yield f"event: message_stop\ndata: {json.dumps(message_stop)}\n\n"

@app.post("/v1/messages")
async def messages_endpoint(request: Request):
    request_id = str(uuid.uuid4())[:8]
    body = await request.json()
    log_entry("request", request_id, body, 0)

    anthropic_model = body.get("model", "claude-sonnet-4-6")

    # Convert Anthropic to OpenAI format
    openai_body = convert_anthropic_to_openai(body, SETTINGS["backend_model"])

    upstream_url = SETTINGS["api_base"].rstrip("/")
    if not upstream_url.endswith("/v1/chat/completions"):
        upstream_url = upstream_url + "/chat/completions" if upstream_url.endswith("/v1") else upstream_url + "/v1/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {SETTINGS['api_key']}"
    }

    async with httpx.AsyncClient(timeout=600.0) as client:
        response = await client.post(
            upstream_url,
            json=openai_body,
            headers=headers,
        )

        if response.status_code != 200:
            error_body = response.text
            log_entry("error", request_id, {"status_code": response.status_code, "body": error_body})
            return Response(content=error_body, status_code=response.status_code, media_type="application/json")

        return StreamingResponse(
            stream_openai_to_anthropic(response, request_id, anthropic_model),
            media_type="text/event-stream",
        )

@app.head("/")
async def head_root():
    return Response(status_code=200)

@app.get("/health")
async def health():
    return {"status": "ok"}

def main():
    uvicorn.run(app, host="127.0.0.1", port=SETTINGS.get("server_port", 8080))

if __name__ == "__main__":
    main()