"""FastAPI application entrypoint.

Registers all endpoints, configures exception handlers, and sets up
the LLMClient as a shared dependency via FastAPI's lifespan.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.responses import StreamingResponse

from app.client import (
    APIConnectionError,
    LLMClient,
    LLMError,
    RateLimitError,
    ResponseParseError,
    TokenLimitError,
)
from app.config import Settings
from app.models import (
    CompletionRequest,
    CompletionResponse,
    ErrorResponse,
    HealthResponse,
    StructuredRequest,
    StructuredResponse,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — create and tear down shared resources
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared state when the app starts.

    The Settings and LLMClient instances are stored on app.state so they
    can be accessed from dependency-injection functions below.
    """
    settings = Settings()

    # Ensure logs directory exists
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    log_level = settings.LOG_LEVEL.upper()
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "app.log", encoding="utf-8"),
        ],
    )

    app.state.settings = settings
    app.state.llm_client = LLMClient(settings)

    logger.info(
        "LLM Wrapper started — model=%s, timeout=%ds",
        settings.DEFAULT_MODEL,
        settings.REQUEST_TIMEOUT_SECONDS,
    )
    yield


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="LLM Wrapper Core",
    description=(
        "A raw LLM wrapper over Groq's API using httpx. "
        "No SDK, no abstractions — every HTTP detail is visible."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Dependency injection helpers
# ---------------------------------------------------------------------------


def get_settings(request: Request) -> Settings:
    """Retrieve the Settings instance from app state.

    Args:
        request: The incoming FastAPI request (injected automatically).

    Returns:
        The application Settings.
    """
    return request.app.state.settings


def get_llm_client(request: Request) -> LLMClient:
    """Retrieve the LLMClient instance from app state.

    Args:
        request: The incoming FastAPI request (injected automatically).

    Returns:
        The shared LLMClient.
    """
    return request.app.state.llm_client


# ---------------------------------------------------------------------------
# Global exception handlers
# ---------------------------------------------------------------------------


@app.exception_handler(RateLimitError)
async def rate_limit_handler(_request: Request, exc: RateLimitError) -> JSONResponse:
    """Handle rate-limit errors from the Groq API."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="rate_limit_exceeded",
            message=exc.message,
            status_code=exc.status_code,
        ).model_dump(),
    )


@app.exception_handler(TokenLimitError)
async def token_limit_handler(_request: Request, exc: TokenLimitError) -> JSONResponse:
    """Handle token-limit errors from the Groq API."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="token_limit_exceeded",
            message=exc.message,
            status_code=exc.status_code,
        ).model_dump(),
    )


@app.exception_handler(APIConnectionError)
async def connection_handler(
    _request: Request, exc: APIConnectionError
) -> JSONResponse:
    """Handle network/timeout errors reaching the Groq API."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="api_connection_error",
            message=exc.message,
            status_code=exc.status_code,
        ).model_dump(),
    )


@app.exception_handler(ResponseParseError)
async def parse_error_handler(
    _request: Request, exc: ResponseParseError
) -> JSONResponse:
    """Handle failures parsing the LLM's structured output."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="response_parse_error",
            message=exc.message,
            status_code=exc.status_code,
        ).model_dump(),
    )


@app.exception_handler(LLMError)
async def llm_error_handler(_request: Request, exc: LLMError) -> JSONResponse:
    """Catch-all for any LLMError subclass not handled above."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="llm_error",
            message=exc.message,
            status_code=exc.status_code,
        ).model_dump(),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
) -> HealthResponse:
    """Return application health and API connectivity status.

    Pings Groq's /models endpoint to verify the API key is valid and the
    service is reachable.
    """
    reachable = await llm_client.check_connectivity()
    return HealthResponse(
        status="healthy",
        default_model=settings.DEFAULT_MODEL,
        api_reachable=reachable,
    )


@app.post("/complete", response_model=CompletionResponse)
async def complete(
    body: CompletionRequest,
    llm_client: LLMClient = Depends(get_llm_client),
) -> CompletionResponse:
    """Send a chat completion request and return the full response.

    Accepts an ordered list of messages and optional model overrides.
    Returns the generated text, model used, and token usage breakdown.
    """
    messages = [msg.model_dump() for msg in body.messages]

    result = await llm_client.complete_async(
        messages=messages,
        model=body.model,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
    )

    return CompletionResponse(
        text=result["text"],
        model=result["model"],
        usage=result["usage"],
    )


@app.post("/complete/stream")
async def complete_stream(
    body: CompletionRequest,
    llm_client: LLMClient = Depends(get_llm_client),
) -> StreamingResponse:
    """Stream completion tokens as Server-Sent Events.

    Each SSE event contains a single token.  The stream ends with a
    'data: [DONE]' event so the client knows the generation is complete.

    The response uses text/event-stream content type, which tells browsers
    and HTTP clients to process the response incrementally rather than
    buffering the entire body.
    """
    messages = [msg.model_dump() for msg in body.messages]

    async def event_generator() -> AsyncIterator[str]:
        """Yield SSE-formatted events from the LLM stream."""
        async for token in llm_client.stream(
            messages=messages,
            model=body.model,
            max_tokens=body.max_tokens,
        ):
            # SSE format: each event is "data: <payload>\n\n"
            yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            # Prevent proxies from buffering the stream
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/complete/structured", response_model=StructuredResponse)
async def complete_structured(
    body: StructuredRequest,
    llm_client: LLMClient = Depends(get_llm_client),
) -> StructuredResponse:
    """Request a structured JSON response matching a provided schema.

    The schema is injected into the system prompt and JSON mode is enabled
    so the model is constrained to output valid JSON.  The response is
    parsed and validated before being returned.

    Returns a 422 error if the model's output cannot be parsed or does
    not match the expected shape.
    """
    messages = [msg.model_dump() for msg in body.messages]

    result = await llm_client.complete_structured(
        messages=messages,
        response_schema=body.response_schema,
        model=body.model,
        max_tokens=body.max_tokens,
    )

    return StructuredResponse(
        data=result["data"],
        model=result["model"],
        usage=result["usage"],
    )
