# LLM Wrapper Core

A raw LLM wrapper that talks directly to [Groq's API](https://console.groq.com/) using **httpx** — no SDK, no LangChain, no abstractions.  Every HTTP interaction is visible in the source code, making this an ideal project for understanding how LLM APIs actually work under the hood.

## What This Project Is

Most LLM tutorials hide the HTTP layer behind SDKs and frameworks.  This project strips all of that away:

- **Raw HTTP calls** via `httpx` — you can read every header, payload, and response
- **Manual SSE parsing** — the streaming code parses Server-Sent Events line by line
- **Explicit error handling** — rate limits, token limits, and timeouts are handled with clear custom exceptions
- **JSON mode** — structured outputs use Groq's `response_format` parameter directly

## File Guide

| File | Purpose |
|------|---------|
| `app/main.py` | FastAPI app — endpoints, exception handlers, dependency injection |
| `app/client.py` | `LLMClient` class — all HTTP communication with Groq |
| `app/models.py` | Pydantic v2 request/response models |
| `app/config.py` | Settings loaded from environment variables via `pydantic-settings` |
| `app/utils.py` | Token estimation and JSON response parsing helpers |
| `docs/architecture.md` | Deep-dive into the internal request/response lifecycle |

## Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** installed (`pip install uv` or see [install docs](https://docs.astral.sh/uv/getting-started/installation/))
- A **Groq API key** — get one free at [console.groq.com/keys](https://console.groq.com/keys)

## Setup

```bash
# Clone and enter the project
cd llm-wrapper-core

# Create virtual environment and install dependencies
uv sync

# Copy the env template and add your Groq API key
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_your_real_key

# Start the dev server (with auto-reload)
uv run uvicorn app.main:app --reload

# Or start in production mode (no reload)
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The API will be running at `http://localhost:8000`.  Interactive docs are at `/docs`.

## Endpoints

### GET /health

Check that the app is running and the Groq API is reachable.

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "default_model": "llama-3.3-70b-versatile",
  "api_reachable": true
}
```

### POST /complete

Send a chat completion request and get the full response.

```bash
curl -X POST http://localhost:8000/complete \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain what an API is in one sentence."}
    ]
  }'
```

```json
{
  "text": "An API is a set of rules that allows different software applications to communicate with each other.",
  "model": "llama-3.3-70b-versatile",
  "usage": {
    "prompt_tokens": 18,
    "completion_tokens": 22,
    "total_tokens": 40
  }
}
```

Override defaults with optional fields:

```bash
curl -X POST http://localhost:8000/complete \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "You are a pirate."},
      {"role": "user", "content": "Tell me about Python."}
    ],
    "model": "llama3-8b-8192",
    "temperature": 0.9,
    "max_tokens": 200
  }'
```

### POST /complete/stream

Stream tokens as they are generated.  The response is a stream of Server-Sent Events.

```bash
curl -N -X POST http://localhost:8000/complete/stream \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Write a haiku about coding."}
    ]
  }'
```

```
data: {"token": "Lines"}
data: {"token": " of"}
data: {"token": " code"}
data: {"token": " align"}
...
data: [DONE]
```

### POST /complete/structured

Request a JSON response matching a specific schema.

```bash
curl -X POST http://localhost:8000/complete/structured \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Give me info about Python the programming language."}
    ],
    "response_schema": {
      "type": "object",
      "properties": {
        "name": {"type": "string"},
        "year_created": {"type": "integer"},
        "creator": {"type": "string"},
        "main_use_cases": {"type": "array", "items": {"type": "string"}}
      },
      "required": ["name", "year_created", "creator", "main_use_cases"]
    }
  }'
```

```json
{
  "data": {
    "name": "Python",
    "year_created": 1991,
    "creator": "Guido van Rossum",
    "main_use_cases": ["web development", "data science", "automation", "AI/ML"]
  },
  "model": "llama-3.3-70b-versatile",
  "usage": {
    "prompt_tokens": 95,
    "completion_tokens": 48,
    "total_tokens": 143
  }
}
```

**Limitations of structured outputs:**

- The model may not always follow the schema perfectly, especially with complex nested structures
- JSON mode guarantees valid JSON but not schema conformance — the wrapper validates and raises a `422` error if the shape doesn't match
- Very large schemas increase prompt token usage since the schema is injected into the system message

## How Streaming Works (SSE)

A regular `/complete` request waits for the model to finish generating all tokens, then returns the complete text in one response.  This can take several seconds for long responses.

Streaming uses **Server-Sent Events (SSE)** — a simple HTTP-based protocol where the server keeps the connection open and sends data incrementally:

1. The client sends a POST request with the same payload
2. The server sends `Content-Type: text/event-stream` and keeps the connection open
3. As Groq generates each token, it sends an SSE line: `data: {"choices":[{"delta":{"content":"hello"}}]}`
4. The wrapper parses each `data:` line, extracts the token, and forwards it to the client
5. When generation finishes, Groq sends `data: [DONE]` and the stream ends

This is the same protocol used by ChatGPT's streaming interface.

## Error Responses

All errors return a consistent JSON shape:

```json
{
  "error": "rate_limit_exceeded",
  "message": "Rate limit exceeded: Too many requests",
  "status_code": 429
}
```

| Error Type | Status | When |
|-----------|--------|------|
| `rate_limit_exceeded` | 429 | Too many requests to Groq |
| `token_limit_exceeded` | 400 | Input exceeds model context window |
| `api_connection_error` | 502 | Network/timeout reaching Groq |
| `response_parse_error` | 422 | Structured output is not valid JSON |
| `llm_error` | 5xx | Any other Groq API error |
