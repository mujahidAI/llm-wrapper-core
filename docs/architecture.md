# Architecture: How the Wrapper Works Internally

This document traces the full lifecycle of a request through the LLM wrapper — from HTTP request to Groq API call and back.

## Request/Response Lifecycle

```
Client                FastAPI (main.py)           LLMClient (client.py)           Groq API
  │                        │                            │                            │
  │──POST /complete───────▶│                            │                            │
  │                        │──validate request──────────│                            │
  │                        │  (Pydantic models.py)      │                            │
  │                        │                            │                            │
  │                        │──call complete_async()────▶│                            │
  │                        │                            │──build payload─────────────│
  │                        │                            │  (model, messages,         │
  │                        │                            │   max_tokens, temp)        │
  │                        │                            │                            │
  │                        │                            │──POST /chat/completions───▶│
  │                        │                            │  Authorization: Bearer key │
  │                        │                            │  Content-Type: json        │
  │                        │                            │                            │
  │                        │                            │◀──200 OK + JSON body───────│
  │                        │                            │  {choices, usage, model}   │
  │                        │                            │                            │
  │                        │                            │──extract text + usage──────│
  │                        │◀──return dict──────────────│                            │
  │                        │                            │                            │
  │                        │──wrap in CompletionResponse│                            │
  │◀──200 JSON─────────────│                            │                            │
```

### Step by Step

1. **Client sends a POST request** to `/complete` with a JSON body containing messages and optional overrides.

2. **FastAPI validates the request** using the `CompletionRequest` Pydantic model. Invalid requests are rejected with a 422 before any LLM logic runs.

3. **The endpoint calls `LLMClient.complete_async()`**, passing the messages and any overrides. The endpoint code in `main.py` is thin — it serializes the Pydantic models to dicts and delegates to the client.

4. **`LLMClient` builds the HTTP payload** using `_build_payload()`. This fills in defaults (model, max_tokens) from Settings and constructs the exact JSON body that Groq expects. The payload follows the OpenAI Chat Completions format.

5. **`LLMClient` sends the request** to `https://api.groq.com/openai/v1/chat/completions` using `httpx.AsyncClient`. The Authorization header carries the Groq API key.

6. **If the response is not 200**, `_handle_error_response()` inspects the status code and error body, then raises the appropriate custom exception (`RateLimitError`, `TokenLimitError`, etc.).

7. **On success**, the client extracts the generated text from `choices[0].message.content` and the token usage from the `usage` object.

8. **Back in the endpoint**, the result dict is wrapped in a `CompletionResponse` Pydantic model and returned as JSON.

9. **If any `LLMError` was raised**, FastAPI's global exception handlers catch it and return a consistent `ErrorResponse` shape — the caller never sees raw stack traces or Groq-specific error formats.

## How Streaming Differs

A streaming request follows the same initial path, but diverges at steps 4–7:

### Regular Completion (Buffered)
- Groq generates **all tokens**, then sends the complete JSON response
- The client receives one response containing the full text
- Simple but slow for long responses — the user stares at a spinner

### Streaming Completion (SSE)
- The request includes `"stream": true` in the payload
- Groq keeps the HTTP connection open and sends tokens incrementally
- Each token arrives as an **SSE event**: `data: {"choices":[{"delta":{"content":"token"}}]}`
- The final event is `data: [DONE]`
- The wrapper's `stream()` method is an **async generator** — it reads lines from the response and yields each token as it arrives
- FastAPI's `StreamingResponse` forwards these tokens to the client in real time

**Why this matters:**  Streaming lets users see the response build up in real time (like ChatGPT).  Without streaming, they'd wait 2-10 seconds seeing nothing, then get the full response at once.

### SSE Wire Format

What actually flows over the HTTP connection during a stream:

```
HTTP/1.1 200 OK
Content-Type: text/event-stream

data: {"id":"...","choices":[{"delta":{"role":"assistant"},...}]}

data: {"id":"...","choices":[{"delta":{"content":"Hello"},...}]}

data: {"id":"...","choices":[{"delta":{"content":" world"},...}]}

data: [DONE]
```

Each `data:` line is a complete JSON object (except `[DONE]`).  Lines are separated by `\n\n`.  The wrapper parses each line with `json.loads()`, extracts `choices[0].delta.content`, and yields it.

## Token Counting

### What Tokens Are
LLMs don't process text character by character — they split text into **tokens** (word pieces).  "Hello world" is 2 tokens.  "Tokenization" might be 2-3 tokens.  The model has a fixed **context window** (e.g. 8,192 tokens for llama-3.3-70b-versatile) that must fit both the input messages and the generated output.

### Why It Matters
- **Billing**: Groq bills per token (though currently free-tier generous)
- **Context limits**: If your input + max_tokens exceeds the window, the API returns an error
- **Cost estimation**: Before sending a request, you may want to estimate whether it'll fit

### How This Wrapper Handles It
The `utils.py` module provides `estimate_tokens()` using a simple heuristic: **1 token ≈ 4 characters**.  This is a deliberate tradeoff:

- **Accurate approach**: Use `tiktoken` (the library OpenAI uses) to count tokens with the model's actual BPE tokenizer.  Exact but adds a dependency and is model-specific.
- **Our approach**: Character division.  Imprecise (off by ±20%) but zero dependencies, works for any model, and is trivially understandable.

Groq returns **exact** token counts in the response's `usage` field, so the wrapper always reports real numbers — the estimate is only useful for pre-flight checks.

## Structured Outputs

### How They Work
The `/complete/structured` endpoint uses Groq's **JSON mode** (`response_format: {"type": "json_object"}`).  This constrains the model to only output valid JSON — no markdown, no explanatory text, just a JSON object.

The workflow:
1. The caller provides a JSON Schema describing the desired output shape
2. The wrapper injects this schema into a system message: "You must respond with valid JSON conforming to this schema..."
3. JSON mode is enabled in the request payload
4. The raw text response is parsed with `json.loads()`
5. If parsing fails, a `ResponseParseError` (422) is returned

### Limitations
- **JSON mode guarantees valid JSON, but not schema conformance.** The model might return `{"foo": "bar"}` when you asked for `{"name": "...", "age": 0}`.  The wrapper validates the parse but doesn't enforce schema matching (that would require jsonschema validation, an additional dependency).
- **Schema injection uses prompt tokens.** A complex schema means fewer tokens available for the actual question and answer.
- **Models vary in reliability.** Larger models (70B) follow schemas more reliably than smaller ones (8B).

## Raw httpx vs. the Groq SDK

This wrapper intentionally uses **httpx** instead of the official `groq` Python package.  Here's why:

| Aspect | Raw httpx | Groq SDK |
|--------|-----------|----------|
| **Transparency** | Every header, URL, payload visible in code | Abstracted away |
| **Learning value** | See exactly how REST APIs work | Must read SDK source to understand internals |
| **Debugging** | Full control over logging request/response | SDK may hide details |
| **Dependencies** | Just httpx (widely used, well-maintained) | groq package + its own transitive deps |
| **Flexibility** | Easy to add custom headers, retries, middleware | Constrained by SDK design |
| **Maintenance** | Must update if Groq changes endpoints | SDK maintainers handle it |
| **Streaming** | Must parse SSE manually | SDK handles it |

**The tradeoff is clear:** raw httpx is more work but more educational and flexible.  In production, you'd likely use the SDK to reduce maintenance burden.  For learning, raw HTTP is far more valuable.
