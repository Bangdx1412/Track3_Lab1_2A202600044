from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv

load_dotenv()

RAW_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1").strip().rstrip("/")
RAW_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", os.environ.get("LLM_MODEL", "")).strip()
API_KEY = os.environ.get("LLM_API_KEY", "").strip()
TIMEOUT_SECONDS = int(os.environ.get("LLM_TIMEOUT_SECONDS", "60"))
MAX_OUTPUT_TOKENS = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "512"))

_RESOLVED_MODEL_NAME: str | None = None
_AVAILABLE_MODELS: list[str] | None = None


def _dedupe_keep_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def _strip_suffix(text: str, suffix: str) -> str:
    return text[: -len(suffix)] if text.endswith(suffix) else text


def _base_roots(base_url: str) -> list[str]:
    roots = [base_url]

    if base_url.endswith("/v1/chat/completions"):
        roots.append(_strip_suffix(base_url, "/chat/completions"))
    elif base_url.endswith("/chat/completions"):
        roots.append(_strip_suffix(base_url, "/chat/completions"))
    elif base_url.endswith("/api/chat"):
        roots.append(_strip_suffix(base_url, "/api/chat"))
    elif base_url.endswith("/api/generate"):
        roots.append(_strip_suffix(base_url, "/api/generate"))
    elif base_url.endswith("/v1"):
        roots.append(_strip_suffix(base_url, "/v1"))

    return _dedupe_keep_order(roots)


def _build_chat_urls() -> list[str]:
    candidates: list[str] = []

    if RAW_BASE_URL.endswith("/v1/chat/completions") or RAW_BASE_URL.endswith("/chat/completions"):
        candidates.append(RAW_BASE_URL)
    elif RAW_BASE_URL.endswith("/api/chat"):
        candidates.append(RAW_BASE_URL)
    elif RAW_BASE_URL.endswith("/v1"):
        candidates.append(f"{RAW_BASE_URL}/chat/completions")
    else:
        candidates.extend(
            [
                f"{RAW_BASE_URL}/v1/chat/completions",
                f"{RAW_BASE_URL}/chat/completions",
                f"{RAW_BASE_URL}/api/chat",
            ]
        )

    return _dedupe_keep_order(candidates)


def _build_models_urls() -> list[str]:
    candidates: list[str] = []

    for root in _base_roots(RAW_BASE_URL):
        if root.endswith("/v1"):
            candidates.append(f"{root}/models")
        else:
            candidates.extend([f"{root}/v1/models", f"{root}/models", f"{root}/api/tags"])

    return _dedupe_keep_order(candidates)


CHAT_URLS = _build_chat_urls()
MODELS_URLS = _build_models_urls()


def _build_headers() -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "ReflexionLab/1.0",
    }
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return headers


def _build_payload(messages: list[dict[str, Any]], model_name: str, temperature: float, url: str) -> dict[str, Any]:
    if url.endswith("/api/chat"):
        return {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

    return {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": MAX_OUTPUT_TOKENS,
    }


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
                elif "content" in item:
                    text_parts.append(str(item.get("content", "")))
        return "\n".join(part for part in text_parts if part)

    return str(content or "")


def _clean_model_output(text: str) -> str:
    text = text.strip()
    text = re.sub(r"(?is)<think>.*?</think>", "", text).strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    return text


def _extract_content(response_payload: dict[str, Any]) -> str:
    choices = response_payload.get("choices")
    if isinstance(choices, list) and choices:
        first_choice = choices[0]
        if isinstance(first_choice, dict):
            message = first_choice.get("message", {})
            if isinstance(message, dict) and "content" in message:
                return _clean_model_output(_extract_text_blocks(message.get("content")))

            if "text" in first_choice:
                return _clean_model_output(str(first_choice.get("text", "")))

    message = response_payload.get("message")
    if isinstance(message, dict) and "content" in message:
        return _clean_model_output(_extract_text_blocks(message.get("content")))

    if "response" in response_payload:
        return _clean_model_output(str(response_payload.get("response", "")))

    raise ValueError("LLM response does not contain a supported text field.")


def _extract_total_tokens(response_payload: dict[str, Any]) -> int:
    usage = response_payload.get("usage", {})
    if isinstance(usage, dict):
        for key in ("total_tokens", "total_token_count"):
            value = usage.get(key)
            if isinstance(value, int):
                return value

        token_pairs = [
            ("prompt_tokens", "completion_tokens"),
            ("input_tokens", "output_tokens"),
        ]
        for prompt_key, completion_key in token_pairs:
            prompt_tokens = usage.get(prompt_key)
            completion_tokens = usage.get(completion_key)
            if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
                return prompt_tokens + completion_tokens

    prompt_eval_count = response_payload.get("prompt_eval_count")
    eval_count = response_payload.get("eval_count")
    if isinstance(prompt_eval_count, int) and isinstance(eval_count, int):
        return prompt_eval_count + eval_count

    return 0


def _read_http_error_body(err: urllib.error.HTTPError) -> str:
    try:
        return err.read().decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def _request_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_build_headers(), method=method)
    with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def _parse_model_list(payload: dict[str, Any]) -> list[str]:
    if isinstance(payload.get("data"), list):
        return [
            str(item.get("id", "")).strip()
            for item in payload["data"]
            if isinstance(item, dict) and item.get("id")
        ]

    if isinstance(payload.get("models"), list):
        return [
            str(item.get("name", "")).strip()
            for item in payload["models"]
            if isinstance(item, dict) and item.get("name")
        ]

    return []


def _fetch_available_models() -> list[str]:
    global _AVAILABLE_MODELS

    if _AVAILABLE_MODELS is not None:
        return _AVAILABLE_MODELS

    last_err = ""
    for url in MODELS_URLS:
        try:
            payload = _request_json(url, method="GET")
            _AVAILABLE_MODELS = _parse_model_list(payload)
            return _AVAILABLE_MODELS
        except urllib.error.HTTPError as err:
            last_err = f"HTTP {err.code}: {_read_http_error_body(err)}"
        except Exception as err:
            last_err = str(err)

    _AVAILABLE_MODELS = []
    if last_err:
        print(f"LLM models lookup warning: {last_err}")
    return _AVAILABLE_MODELS


def _resolve_model_name() -> str:
    global _RESOLVED_MODEL_NAME

    if _RESOLVED_MODEL_NAME:
        return _RESOLVED_MODEL_NAME

    available_models = _fetch_available_models()

    if RAW_MODEL_NAME:
        if available_models and RAW_MODEL_NAME not in available_models:
            fallback = available_models[0]
            print(
                f"LLM model warning: '{RAW_MODEL_NAME}' was not returned by the model list. "
                f"Falling back to '{fallback}'."
            )
            _RESOLVED_MODEL_NAME = fallback
        else:
            _RESOLVED_MODEL_NAME = RAW_MODEL_NAME
        return _RESOLVED_MODEL_NAME

    if available_models:
        _RESOLVED_MODEL_NAME = available_models[0]
        print(f"LLM model fallback: using discovered model '{_RESOLVED_MODEL_NAME}'.")
        return _RESOLVED_MODEL_NAME

    _RESOLVED_MODEL_NAME = "default"
    print("LLM model warning: could not discover models; using literal model name 'default'.")
    return _RESOLVED_MODEL_NAME


def call_llm(
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    max_retries: int = 1,
) -> tuple[str, int, int]:
    """Call a real LLM endpoint and return (content, total_tokens, latency_ms)."""
    model_name = _resolve_model_name()
    start_time = time.time()
    last_err = "Unknown LLM error"

    for attempt_idx in range(max_retries + 1):
        for url in CHAT_URLS:
            try:
                payload = _build_payload(messages, model_name, temperature, url)
                response_payload = _request_json(url, method="POST", payload=payload)
                latency_ms = int((time.time() - start_time) * 1000)
                content = _extract_content(response_payload)
                total_tokens = _extract_total_tokens(response_payload)
                return content, total_tokens, latency_ms
            except urllib.error.HTTPError as err:
                err_body = _read_http_error_body(err)
                last_err = f"POST {url} -> HTTP {err.code}: {err_body}"
                if err.code not in (404, 405):
                    break
            except Exception as err:
                last_err = f"POST {url} -> {err}"
                break

        if attempt_idx < max_retries:
            time.sleep(min(2, attempt_idx + 1))

    latency_ms = int((time.time() - start_time) * 1000)
    print(f"LLM API Error: {last_err}")
    return "", 0, latency_ms
