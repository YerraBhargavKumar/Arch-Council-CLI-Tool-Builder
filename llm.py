"""Minimal OpenAI-compatible LLM client using only the Python standard library.

Works out of the box with local Ollama (qwen2.5:3b, qwen3, etc.), HuggingFace
Router / Inference endpoints, LM Studio, vLLM, and OpenAI-compatible APIs.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_TIMEOUT = 120.0

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


class LLMError(RuntimeError):
    """Raised when the LLM endpoint fails or returns unusable output."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str = ""
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls) -> "LLMConfig":
        raw_base = (
            os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or _ollama_host_to_v1(os.getenv("OLLAMA_HOST", ""))
            or DEFAULT_BASE_URL
        )
        model = (
            os.getenv("LLM_MODEL")
            or os.getenv("OPENAI_MODEL")
            or DEFAULT_MODEL
        ).strip()
        api_key = (
            os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("HF_TOKEN")
            or ""
        ).strip()

        raw_timeout = os.getenv("LLM_TIMEOUT", "").strip()
        timeout = DEFAULT_TIMEOUT
        if raw_timeout:
            try:
                timeout = float(raw_timeout)
            except ValueError as exc:
                raise LLMError(f"LLM_TIMEOUT must be a number, got {raw_timeout!r}") from exc

        return cls(
            base_url=raw_base.strip().rstrip("/"),
            model=model,
            api_key=api_key,
            timeout=timeout,
        )

    @property
    def chat_completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def describe(self) -> str:
        return f"{self.model} @ {self.base_url}"


def _ollama_host_to_v1(host: str) -> str:
    cleaned = host.strip().rstrip("/")
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    if cleaned.endswith("/v1") or cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/v1"


def _strip_thinking_tags(text: str) -> str:
    # Qwen3 and other reasoning models emit <think>...</think> before JSON.
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    return cleaned.strip()


def _try_parse_json_object(candidate: str) -> dict[str, Any] | None:
    for variant in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
        try:
            parsed = json.loads(variant)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _extract_balanced_objects(text: str) -> list[str]:
    """Find top-level {...} slices while ignoring braces inside JSON strings."""
    objects: list[str] = []
    start = -1
    depth = 0
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                objects.append(text[start : idx + 1])
                start = -1

    return objects


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from messy LLM output (thinking tags, prose, fences)."""
    cleaned = _strip_thinking_tags(raw_text)

    direct = _try_parse_json_object(cleaned)
    if direct is not None:
        return direct

    for match in _CODE_FENCE_RE.finditer(cleaned):
        fenced = _try_parse_json_object(match.group(1).strip())
        if fenced is not None:
            return fenced

    # Walk balanced objects from the end so a final answer beats stray braces in prose.
    for snippet in reversed(_extract_balanced_objects(cleaned)):
        parsed = _try_parse_json_object(snippet)
        if parsed is not None:
            return parsed

    preview = cleaned[:240].replace("\n", " ")
    raise ValueError(f"Could not extract a JSON object from model output: {preview!r}")


def _validate_required_keys(data: dict[str, Any], required_keys: list[str]) -> dict[str, str]:
    missing = [key for key in required_keys if not str(data.get(key, "")).strip()]
    if missing:
        raise ValueError(f"Missing or empty JSON fields: {', '.join(missing)}")
    return {key: str(data[key]).strip() for key in required_keys}


def _extract_message_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise LLMError(f"Unexpected response payload (no choices): {str(payload)[:240]}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    # Some OpenAI-compatible gateways return content as a list of typed parts.
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    raise LLMError(f"Unexpected message content type: {type(content).__name__}")


TransportFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


def _urllib_post_json(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise LLMError(f"HTTP {exc.code} from {url}: {detail[:400]}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(
            f"Could not reach {url} ({exc.reason}). "
            "If using Ollama, make sure it is running (e.g. `ollama serve`)."
        ) from exc

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Endpoint returned non-JSON body: {raw[:240]!r}") from exc


class LLMClient:
    """Thin chat-completions wrapper with JSON fallback and one repair retry."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        transport: TransportFn | None = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self._transport = transport or _urllib_post_json
        self._use_response_format = True

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _call_chat(self, messages: list[dict[str, str]], temperature: float) -> str:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if self._use_response_format:
            body["response_format"] = {"type": "json_object"}

        try:
            payload = self._transport(
                self.config.chat_completions_url,
                body,
                self._headers(),
                self.config.timeout,
            )
        except LLMError as exc:
            # Smaller/older OpenAI-compatible servers sometimes reject response_format.
            err_lower = str(exc).lower()
            if self._use_response_format and "http 400" in err_lower and (
                "response_format" in err_lower or "json_object" in err_lower
            ):
                self._use_response_format = False
                body.pop("response_format", None)
                payload = self._transport(
                    self.config.chat_completions_url,
                    body,
                    self._headers(),
                    self.config.timeout,
                )
            else:
                raise

        return _extract_message_text(payload)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        required_keys: list[str],
        temperature: float = 0.4,
    ) -> dict[str, str]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        raw = self._call_chat(messages, temperature=temperature)
        try:
            return _validate_required_keys(parse_json_response(raw), required_keys)
        except ValueError as first_error:
            # Give small local models one tight repair pass before failing.
            repair_messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"Your previous reply could not be used ({first_error}). "
                        f"Reply again with ONLY a valid JSON object containing non-empty string keys: "
                        f"{', '.join(required_keys)}."
                    ),
                },
            ]
            repaired_raw = self._call_chat(repair_messages, temperature=0.1)
            try:
                return _validate_required_keys(parse_json_response(repaired_raw), required_keys)
            except ValueError as second_error:
                raise LLMError(
                    f"Model {self.config.model} failed to return valid JSON after retry: "
                    f"{second_error}"
                ) from second_error
