"""OpenAI-compatible cloud chat backend for the desktop agent.

``LocalCodingAgent`` only talks to its model through
``model.create_chat_completion(messages=..., temperature=..., max_tokens=...,
stream=...)``. ``CloudChatModel`` implements that exact contract against any
OpenAI-compatible ``/chat/completions`` endpoint, so the rest of the agent code
runs unchanged when a cloud provider is selected.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any, NoReturn
from urllib.parse import urlparse

import httpx

CLOUD_PROVIDER = "OpenAI API"

# NVIDIA's hosted NIM API. Its IPv4 endpoint is unreachable from some networks
# (TCP connect times out), so Detect falls back to the bundled catalog below.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_LEGACY_BASE_URL = "https://ai.api.nvidia.com/v1"

# Known endpoints that may be unreachable from some networks.
# When Detect times out for these, the bundled catalog is used as a fallback.
RESTRICTED_ENDPOINTS: dict[str, str] = {
    "nvidia": NVIDIA_BASE_URL,      # integrate.api.nvidia.com/v1
    "together": "https://api.together.xyz/v1",  # may be restricted too
}

# Well-known NVIDIA NIM hosted model IDs. Kept as a curated offline snapshot so
# "Detect" still returns a usable list when the live endpoint can't be reached;
# it is always labelled as the built-in catalog, never the live list.
NVIDIA_MODEL_CATALOG: list[str] = [
    "meta/llama-4-maverick",
    "meta/llama-4-scout",
    "meta/llama-3.3-70b-instruct",
    "meta/llama-3.1-8b-instruct",
    "meta/llama-3.1-70b-instruct",
    "meta/llama-3.1-405b-instruct",
    "meta/llama-3.2-1b-instruct",
    "meta/llama-3.2-3b-instruct",
    "meta/llama-3.2-11b-vision-instruct",
    "nvidia/llama-3.1-nemotron-70b-instruct",
    "nvidia/llama-3.1-nemotron-ultra-253b-v1",
    "nvidia/nemotron-4-340b-instruct",
    "deepseek-ai/deepseek-r1",
    "deepseek-ai/deepseek-v3",
    "qwen/qwen3-235b-a22b",
    "qwen/qwen2.5-72b-instruct",
    "mistralai/mistral-7b-instruct-v0.3",
    "mistralai/mixtral-8x7b-instruct",
    "mistralai/mixtral-8x22b-instruct",
    "mistralai/codestral-22b-instruct",
    "google/gemma-3-27b-it",
    "google/gemma-3-12b-it",
    "google/gemma-2-27b-it",
    "microsoft/phi-3.5-mini-instruct",
    "microsoft/phi-3-medium-128k-instruct",
    "databricks/dbrx-instruct",
    "ai21labs/jamba-1-5-large",
    "allenai/olmo-7b-instruct",
    "upstage/solar-10.7b-instruct-v1",
]


# Well-known Together AI hosted model IDs, kept as a curated offline snapshot
# so "Detect" still returns a usable list when the live endpoint can't be
# reached. Mirrors the NVIDIA catalog fallback above.
TOGETHER_MODEL_CATALOG: list[str] = [
    "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "meta-llama/Llama-3.2-90B-Vision-Instruct-Turbo",
    "meta-llama/Llama-3.1-8B-Instruct-Turbo",
    "meta-llama/Llama-3.1-70B-Instruct-Turbo",
    "meta-llama/Llama-3.1-405B-Instruct-Turbo",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-R1",
    "Qwen/Qwen2.5-72B-Instruct-Turbo",
    "Qwen/Qwen2.5-7B-Instruct-Turbo",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "mistralai/Mistral-7B-Instruct-v0.1",
    "google/gemma-2-27b-it",
]


def together_model_catalog() -> list[str]:
    """The bundled known Together AI model catalog (offline fallback)."""
    return list(TOGETHER_MODEL_CATALOG)


def nvidia_model_catalog() -> list[str]:
    """The bundled known Nvidia NIM model catalog (offline fallback)."""
    return list(NVIDIA_MODEL_CATALOG)


def is_nvidia_endpoint(base_url: str) -> bool:
    """Whether a base URL points at Nvidia's hosted NIM API."""
    base = (base_url or "").strip().rstrip("/")
    return base in (NVIDIA_BASE_URL, NVIDIA_LEGACY_BASE_URL)


def _is_connect_failure(error: str) -> bool:
    low = (error or "").lower()
    return "timeout" in low or "connect" in low


def fallback_models(base_url: str, error: str, model_ids: list[str]) -> tuple[list[str], bool]:
    """Apply the offline catalog fallback for unreachable known providers.

    Returns ``(models, used_fallback)``: the live list is kept when present;
    for any known restricted endpoint a connect/timeout failure yields the
    bundled catalogue so the user still gets a usable list to pick from.
    """
    if model_ids or not _is_connect_failure(error):
        return model_ids, False
    base = (base_url or "").strip().rstrip("/")
    if base in (NVIDIA_BASE_URL, NVIDIA_LEGACY_BASE_URL):
        return nvidia_model_catalog(), True
    if base == "https://api.together.xyz/v1":
        return together_model_catalog(), True
    return model_ids, False


def endpoint_needs_key(base_url: str) -> bool:
    """Hosted endpoints need an API key; local ones (Ollama, LM Studio, …) don't."""
    try:
        host = urlparse(base_url).netloc.split(":")[0].lower()
    except Exception:
        return True
    return host not in ("localhost", "127.0.0.1", "::1")


def bearer_token(api_key: str) -> str:
    """Return the API key without a leading ``Bearer `` scheme prefix.

    Users occasionally paste the whole ``Authorization`` header value ("Bearer
    sk-...") into the key field. The header is built as ``Bearer <key>``, so
    without this the request would send ``Bearer Bearer sk-...`` and every
    endpoint answers 401.
    """
    key = (api_key or "").strip()
    if key.lower().startswith("bearer "):
        key = key[len("Bearer "):].strip()
    return key

CLOUD_PROVIDER_PRESETS: list[dict[str, str]] = [
    {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    {
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
    },
    {
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
    {
        "name": "Together AI",
        "base_url": "https://api.together.xyz/v1",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    },
    {
        "name": "Mistral",
        "base_url": "https://api.mistral.ai/v1",
        "model": "mistral-small-latest",
    },
    {
        "name": "Ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1",
    },
    {
        "name": "Nvidia",
        "base_url": NVIDIA_BASE_URL,
        "model": "meta/llama-3.1-8b-instruct",
    },
    {
        "name": "LM Studio",
        "base_url": "http://localhost:1234/v1",
        "model": "",
    },
    {
        "name": "vLLM",
        "base_url": "http://localhost:8000/v1",
        "model": "",
    },
]


def provider_presets() -> list[dict[str, str]]:
    """Return copies of the built-in OpenAI-compatible provider presets."""
    return [dict(entry) for entry in CLOUD_PROVIDER_PRESETS]


def fetch_models(base_url: str, api_key: str = "", timeout: float = 12.0) -> list[str]:
    """Return the model IDs advertised by an OpenAI-compatible ``/models`` endpoint.

    The endpoint is the well-known ``GET {base_url}/models``. An empty API key
    is allowed for local endpoints (Ollama, LM Studio, vLLM); hosted providers
    answer 401 without one. A base URL that already ends in ``/models`` is used
    as-is (users often paste the full endpoint). Redirects are followed —
    some endpoints answer ``/models`` with a redirect to a canonical URL.
    """
    base = base_url.rstrip("/")
    url = base if base.endswith("/models") else base + "/models"
    headers: dict[str, str] = {}
    key = bearer_token(api_key)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        response = client.get(url, headers=headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"Cloud error {response.status_code}: {response.text[:200]}"
            )
        data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError("Cloud /models response was not an object.")
        return [
            str(entry["id"])
            for entry in data.get("data", [])
            if isinstance(entry, dict) and entry.get("id")
        ]


class CloudChatModel:
    """Minimal OpenAI-compatible chat adapter exposing ``create_chat_completion``.

    Non-streaming calls return a plain dict shaped like a llama.cpp response
    (``{"choices": [{"message": {"content": ...}}]}``). Streaming calls return a
    generator of llama.cpp-shaped chunks
    (``{"choices": [{"delta": {"content": ...}}]}``), which the agent iterates
    directly. ``last_error`` records the most recent request failure so the UI
    can surface diagnostics when the agent swallows individual call errors.

    Timeouts are split into connect and per-read deadlines (``connect_timeout``,
    ``read_timeout``). A read timeout mid-stream after tokens were already
    produced stops the stream gracefully instead of raising, so the agent does
    not re-issue an expensive full non-streaming request just because a slow
    response stalled between chunks; the stall is recorded in ``last_error``.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        should_cancel: Callable[[], bool] | None = None,
        connect_timeout: float = 12.0,
        read_timeout: float = 300.0,
    ) -> None:
        if not api_key and endpoint_needs_key(base_url):
            raise ValueError("An API key is required for the OpenAI API provider.")
        if not base_url:
            raise ValueError("A base URL is required for the OpenAI API provider.")
        if not model:
            raise ValueError("A cloud model name is required.")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model_name = model
        self.should_cancel = should_cancel or (lambda: False)
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self.last_error: Exception | None = None

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def endpoint(self) -> str:
        return f"{self._base_url}/chat/completions"

    def create_chat_completion(self, **kwargs: Any) -> Any:
        messages = kwargs.get("messages")
        if not messages:
            raise ValueError("No messages provided.")
        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "temperature": float(kwargs.get("temperature", 0.7)),
            "max_tokens": int(kwargs.get("max_tokens", 2048)),
        }
        if kwargs.get("stream"):
            payload["stream"] = True
            return self._stream(payload)
        return self._completion(payload)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = bearer_token(self._api_key)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self._connect_timeout,
            read=self._read_timeout,
            write=self._read_timeout,
            pool=self._connect_timeout,
        )

    def _fail(self, message: str) -> NoReturn:
        error = RuntimeError(message)
        self.last_error = error
        raise error

    def _record_error(self, message: str) -> None:
        self.last_error = RuntimeError(message)

    def _completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=self._timeout()) as client:
                response = client.post(
                    self.endpoint, json=payload, headers=self._headers()
                )
        except httpx.HTTPError as exc:
            self._fail(f"Cloud request failed: {exc}")
        if response.status_code != 200:
            self._fail(self._error_text(response))
        return response.json()

    def _stream(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        def iterator() -> Iterator[dict[str, Any]]:
            yielded_any = False
            try:
                with httpx.Client(timeout=self._timeout()) as client:
                    with client.stream(
                        "POST", self.endpoint, json=payload, headers=self._headers()
                    ) as response:
                        if response.status_code != 200:
                            self._fail(self._error_text(response))
                        for line in response.iter_lines():
                            if self.should_cancel():
                                return
                            content = self._sse_content(line)
                            if content:
                                yielded_any = True
                                yield {"choices": [{"delta": {"content": content}}]}
            except httpx.ReadTimeout as exc:
                if yielded_any:
                    self._record_error(f"Cloud stream timed out mid-response: {exc}")
                    return
                self._fail(f"Cloud request timed out: {exc}")
            except httpx.HTTPError as exc:
                if yielded_any:
                    self._record_error(f"Cloud stream failed mid-response: {exc}")
                    return
                self._fail(f"Cloud request failed: {exc}")

        return iterator()

    @staticmethod
    def _sse_content(line: str) -> str:
        """Extract the delta content from one SSE line, or '' when not relevant."""
        if not line or not line.startswith("data:"):
            return ""
        data = line[len("data:") :].strip()
        if not data or data == "[DONE]":
            return ""
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            return ""
        choices = obj.get("choices") or []
        if not choices:
            return ""
        delta = choices[0].get("delta") or {}
        return delta.get("content") or ""

    @staticmethod
    def _error_text(response: httpx.Response) -> str:
        try:
            body = response.json()
            message = (body.get("error") or {}).get("message") or str(body)
        except Exception:
            message = response.text[:500]
        return f"Cloud error {response.status_code}: {message}"