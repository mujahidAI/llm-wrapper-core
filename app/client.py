"""Core LLM client that communicates directly with Groq's REST API.

This module deliberately avoids the official Groq SDK to make every HTTP
interaction visible and educational.  All requests go through httpx,
giving full control over headers, timeouts, retries, and streaming.

Groq's API is OpenAI-compatible, so the request/response shapes follow
the OpenAI Chat Completions specification:
https://platform.openai.com/docs/api-reference/chat/completions
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.config import Settings
from app.models import TokenUsage
from app.utils import parse_json_response

logger = logging.getLogger(__name__)

GROQ_API_BASE = "https://api.groq.com/openai/v1"
COMPLETIONS_ENDPOINT = f"{GROQ_API_BASE}/chat/completions"
MODELS_ENDPOINT = f"{GROQ_API_BASE}/models"


# ---------------------------------------------------------------------------
# Custom exceptions — callers should never see raw httpx or Groq errors
# ---------------------------------------------------------------------------


class LLMError(Exception):
    """Base exception for all LLM client errors.

    Attributes:
        message: Human-readable error description.
        status_code: HTTP status code to surface to the API caller.
    """

    def __init__(self, message: str, status_code: int = 500) -> None:
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class RateLimitError(LLMError):
    """Raised when Groq returns HTTP 429 (rate limit exceeded)."""

    def __init__(
        self, message: str = "Rate limit exceeded. Please retry later."
    ) -> None:
        super().__init__(message, status_code=429)


class TokenLimitError(LLMError):
    """Raised when the request exceeds the model's context window."""

    def __init__(
        self, message: str = "Request exceeds the model's token limit."
    ) -> None:
        super().__init__(message, status_code=400)


class APIConnectionError(LLMError):
    """Raised on network or timeout failures reaching the Groq API."""

    def __init__(self, message: str = "Failed to connect to the Groq API.") -> None:
        super().__init__(message, status_code=502)


class ResponseParseError(LLMError):
    """Raised when the model's response cannot be parsed as expected."""

    def __init__(self, message: str = "Failed to parse the model's response.") -> None:
        super().__init__(message, status_code=422)


# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------


class LLMClient:
    """HTTP client for Groq's chat completions API.

    Provides synchronous, asynchronous, streaming, and structured-output
    completion methods.  All methods translate Groq/HTTP errors into clean
    custom exceptions so that callers never deal with raw SDK or network
    errors directly.

    Args:
        settings: Application settings containing the API key and defaults.
    """

    def __init__(self, settings: Settings) -> None:
        self._api_key: str = settings.GROQ_API_KEY
        self._default_model: str = settings.DEFAULT_MODEL
        self._default_max_tokens: int = settings.DEFAULT_MAX_TOKENS
        self._timeout: int = settings.REQUEST_TIMEOUT_SECONDS

        self._headers: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    # ---- internal helpers ----

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        model: str | None,
        max_tokens: int | None,
        temperature: float | None = None,
        *,
        stream: bool = False,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        """Build the JSON payload for a chat completions request.

        Args:
            messages: Conversation messages in OpenAI format.
            model: Model identifier, falls back to DEFAULT_MODEL.
            max_tokens: Token generation cap, falls back to DEFAULT_MAX_TOKENS.
            temperature: Sampling temperature, omitted if None.
            stream: Whether to request a streaming response.
            json_mode: Whether to enable Groq's JSON output mode.

        Returns:
            Dict ready to be serialized and sent as the request body.
        """
        payload: dict[str, Any] = {
            "model": model or self._default_model,
            "messages": messages,
            "max_tokens": max_tokens or self._default_max_tokens,
            "stream": stream,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if json_mode:
            # Groq supports OpenAI-compatible response_format
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _handle_error_response(self, response: httpx.Response) -> None:
        """Inspect an HTTP error response and raise the appropriate exception.

        Groq's error body follows {"error": {"message": "...", "type": "..."}}.
        We extract the message to give callers useful context.

        Args:
            response: The httpx Response with a non-2xx status code.

        Raises:
            RateLimitError: On HTTP 429.
            TokenLimitError: On HTTP 400 with a token-related error message.
            LLMError: On any other non-2xx status.
        """
        status = response.status_code

        try:
            body = response.json()
            detail = body.get("error", {}).get("message", response.text)
        except (json.JSONDecodeError, KeyError):
            detail = response.text

        logger.debug("Groq API error %d: %s", status, detail)

        if status == 429:
            raise RateLimitError(f"Rate limit exceeded: {detail}")

        if status == 400 and "token" in detail.lower():
            raise TokenLimitError(f"Token limit error: {detail}")

        raise LLMError(
            message=f"Groq API error ({status}): {detail}",
            status_code=status,
        )

    @staticmethod
    def _extract_usage(data: dict[str, Any]) -> TokenUsage:
        """Extract token usage from a Groq response body.

        Args:
            data: Parsed JSON response from Groq.

        Returns:
            TokenUsage model with prompt, completion, and total counts.
        """
        usage = data.get("usage", {})
        return TokenUsage(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
        )

    # ---- public methods ----

    def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Send a synchronous chat completion request to Groq.

        Args:
            messages: Conversation messages in OpenAI format.
            model: Model identifier override.
            max_tokens: Token generation cap override.
            temperature: Sampling temperature override.

        Returns:
            Dict with keys 'text', 'model', and 'usage' (TokenUsage).

        Raises:
            RateLimitError: If Groq returns HTTP 429.
            TokenLimitError: If the request exceeds the context window.
            APIConnectionError: On network or timeout failures.
            LLMError: On any other API error.
        """
        payload = self._build_payload(messages, model, max_tokens, temperature)
        logger.debug("Groq request (sync): %s", json.dumps(payload, indent=2))

        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    COMPLETIONS_ENDPOINT,
                    headers=self._headers,
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise APIConnectionError(
                f"Request timed out after {self._timeout}s"
            ) from exc
        except httpx.ConnectError as exc:
            raise APIConnectionError(
                "Could not reach the Groq API — check your network"
            ) from exc

        if response.status_code != 200:
            self._handle_error_response(response)

        data = response.json()
        logger.debug("Groq response (sync): %s", json.dumps(data, indent=2))

        text: str = data["choices"][0]["message"]["content"]
        return {
            "text": text,
            "model": data["model"],
            "usage": self._extract_usage(data),
        }

    async def complete_async(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Send an asynchronous chat completion request to Groq.

        Identical to complete() but uses httpx.AsyncClient, making it
        suitable for use inside async FastAPI endpoints without blocking
        the event loop.

        Args:
            messages: Conversation messages in OpenAI format.
            model: Model identifier override.
            max_tokens: Token generation cap override.
            temperature: Sampling temperature override.

        Returns:
            Dict with keys 'text', 'model', and 'usage' (TokenUsage).

        Raises:
            RateLimitError: If Groq returns HTTP 429.
            TokenLimitError: If the request exceeds the context window.
            APIConnectionError: On network or timeout failures.
            LLMError: On any other API error.
        """
        payload = self._build_payload(messages, model, max_tokens, temperature)
        logger.debug("Groq request (async): %s", json.dumps(payload, indent=2))

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    COMPLETIONS_ENDPOINT,
                    headers=self._headers,
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise APIConnectionError(
                f"Request timed out after {self._timeout}s"
            ) from exc
        except httpx.ConnectError as exc:
            raise APIConnectionError(
                "Could not reach the Groq API — check your network"
            ) from exc

        if response.status_code != 200:
            self._handle_error_response(response)

        data = response.json()
        logger.debug("Groq response (async): %s", json.dumps(data, indent=2))

        text: str = data["choices"][0]["message"]["content"]
        return {
            "text": text,
            "model": data["model"],
            "usage": self._extract_usage(data),
        }

    async def stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Stream completion tokens from Groq as they are generated.

        Groq's streaming API follows the Server-Sent Events (SSE) protocol.
        Each line prefixed with "data: " contains a JSON chunk with a
        single token in choices[0].delta.content.  The stream ends when
        the server sends "data: [DONE]".

        This method yields individual token strings, letting the caller
        forward them directly to the client as SSE events.

        Args:
            messages: Conversation messages in OpenAI format.
            model: Model identifier override.
            max_tokens: Token generation cap override.

        Yields:
            Individual token strings as they arrive from Groq.

        Raises:
            RateLimitError: If Groq returns HTTP 429.
            TokenLimitError: If the request exceeds the context window.
            APIConnectionError: On network or timeout failures.
            LLMError: On any other API error.
        """
        payload = self._build_payload(messages, model, max_tokens, stream=True)
        logger.debug("Groq request (stream): %s", json.dumps(payload, indent=2))

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream(
                    "POST",
                    COMPLETIONS_ENDPOINT,
                    headers=self._headers,
                    json=payload,
                ) as response:
                    if response.status_code != 200:
                        # Must read the body before we can inspect the error
                        await response.aread()
                        self._handle_error_response(response)

                    # Each SSE line looks like:  data: {"choices":[...]}
                    # or the terminal:           data: [DONE]
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue

                        data_str = line[len("data: ") :]

                        if data_str.strip() == "[DONE]":
                            break

                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            logger.debug("Skipping unparseable SSE chunk: %s", data_str)
                            continue

                        token: str | None = (
                            chunk.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content")
                        )
                        if token:
                            yield token

        except httpx.TimeoutException as exc:
            raise APIConnectionError(
                f"Streaming request timed out after {self._timeout}s"
            ) from exc
        except httpx.ConnectError as exc:
            raise APIConnectionError(
                "Could not reach the Groq API — check your network"
            ) from exc

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Request a structured JSON response that matches a schema.

        Uses Groq's JSON mode (response_format: {"type": "json_object"})
        and injects the schema into the system prompt so the model knows
        what shape to produce.

        The raw response is validated with parse_json_response() before
        being returned.  If the model produces invalid JSON or the shape
        doesn't match, a ResponseParseError is raised.

        Args:
            messages: Conversation messages in OpenAI format.
            response_schema: JSON Schema dict describing the expected output.
            model: Model identifier override.
            max_tokens: Token generation cap override.

        Returns:
            Dict with keys 'data' (parsed JSON), 'model', and 'usage'.

        Raises:
            ResponseParseError: If the model output is not valid JSON.
            RateLimitError: If Groq returns HTTP 429.
            TokenLimitError: If the request exceeds the context window.
            APIConnectionError: On network or timeout failures.
            LLMError: On any other API error.
        """
        # Inject schema instructions as a system message so the model has
        # clear context on the required output format.
        schema_instruction: dict[str, str] = {
            "role": "system",
            "content": (
                "You must respond with valid JSON that conforms to the "
                "following JSON Schema. Do not include any text outside "
                f"the JSON object.\n\nSchema:\n{json.dumps(response_schema, indent=2)}"
            ),
        }
        augmented_messages = [schema_instruction, *messages]

        payload = self._build_payload(
            augmented_messages, model, max_tokens, json_mode=True
        )
        logger.debug("Groq request (structured): %s", json.dumps(payload, indent=2))

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    COMPLETIONS_ENDPOINT,
                    headers=self._headers,
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise APIConnectionError(
                f"Request timed out after {self._timeout}s"
            ) from exc
        except httpx.ConnectError as exc:
            raise APIConnectionError(
                "Could not reach the Groq API — check your network"
            ) from exc

        if response.status_code != 200:
            self._handle_error_response(response)

        data = response.json()
        logger.debug("Groq response (structured): %s", json.dumps(data, indent=2))

        raw_text: str = data["choices"][0]["message"]["content"]

        try:
            parsed = parse_json_response(raw_text)
        except ValueError as exc:
            raise ResponseParseError(str(exc)) from exc

        return {
            "data": parsed,
            "model": data["model"],
            "usage": self._extract_usage(data),
        }

    async def check_connectivity(self) -> bool:
        """Check whether the Groq API is reachable.

        Sends a lightweight GET to the /models endpoint.  Returns True
        if the API responds with a 2xx status, False otherwise.

        Returns:
            True if the API is reachable, False on any failure.
        """
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(
                    MODELS_ENDPOINT,
                    headers=self._headers,
                )
            return response.status_code == 200
        except httpx.HTTPError:
            return False
