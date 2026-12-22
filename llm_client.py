"""
llm_client.py — Unified Multi-Provider AI Client for GenAI PR 2.
Supports:
  - Google Gemini (via OpenAI-compatible endpoint OR native google-genai SDK)
  - Groq (via OpenAI-compatible endpoint: https://api.groq.com/openai/v1)
  - OpenAI (optional, if OPENAI_API_KEY is funded)
  - Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell) for image generation
"""

import base64
import csv
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Type, TypeVar

import requests
from dotenv import load_dotenv
from openai import OpenAI, AuthenticationError, RateLimitError
from PIL import Image, ImageDraw
from pydantic import BaseModel, ValidationError

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GOOGLE_GENAI = True
except ImportError:
    HAS_GOOGLE_GENAI = False

load_dotenv()

T = TypeVar("T", bound=BaseModel)

MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-4-argon": (4.00, 20.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "meta-llama/llama-4-scout-17b-16e-instruct": (0.11, 0.34),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
}

PROVIDER_DEFAULTS: Dict[str, Dict[str, str]] = {
    "gemini": {
        "api_key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "vision_model_env": "GEMINI_VISION_MODEL",
        "default_model": "gemini-3.8-flash",
        "default_vision_model": "gemini-3.8-flash",
        "base_url": os.getenv(
            "GEMINI_OPENAI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
    },
    "groq": {
        "api_key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "vision_model_env": "GROQ_VISION_MODEL",
        "default_model": "llama-3.3-70b-versatile",
        "default_vision_model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "base_url": os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
    },
    "openai": {
        "api_key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "vision_model_env": "OPENAI_VISION_MODEL",
        "default_model": "gpt-4o-mini",
        "default_vision_model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
    },
}

CALLS_LOG_PATH = Path("calls_log.csv")
LOG_COLUMNS = [
    "timestamp",
    "provider",
    "model",
    "task",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "latency_sec",
    "cost_usd",
    "success",
    "retries",
    "error_type",
]


class ProviderError(Exception):
    def __init__(self, message: str, error_type: str = "api_error"):
        super().__init__(message)
        self.error_type = error_type


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    return round((prompt_tokens / 1_000_000) * in_rate + (completion_tokens / 1_000_000) * out_rate, 6)


def log_call(
    provider: str,
    model: str,
    task: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_sec: float,
    success: bool,
    retries: int = 0,
    error_type: str = "",
    log_path: Path = CALLS_LOG_PATH,
) -> None:
    total_tokens = prompt_tokens + completion_tokens
    cost = estimate_cost(model, prompt_tokens, completion_tokens)
    file_exists = log_path.exists() and log_path.stat().st_size > 0
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "provider": provider,
                "model": model,
                "task": task,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "latency_sec": round(latency_sec, 3),
                "cost_usd": cost,
                "success": success,
                "retries": retries,
                "error_type": error_type,
            }
        )


def get_provider_config(provider: str, vision: bool = False) -> Tuple[str, str, str]:
    p = provider.lower().strip()
    if p not in PROVIDER_DEFAULTS:
        raise ProviderError(f"Unsupported provider '{provider}'. Choose from gemini, groq, openai.", "bad_provider")
    cfg = PROVIDER_DEFAULTS[p]
    api_key = os.getenv(cfg["api_key_env"], "").strip()
    if not api_key or api_key.startswith("your_"):
        raise ProviderError(
            f"Missing API key for '{p}'. Please set {cfg['api_key_env']} in your .env file.",
            "bad_key",
        )
    model = (
        os.getenv(cfg["vision_model_env"], cfg["default_vision_model"])
        if vision
        else os.getenv(cfg["model_env"], cfg["default_model"])
    )
    return api_key, model, cfg["base_url"]


def get_openai_client(provider: str, vision: bool = False) -> Tuple[OpenAI, str]:
    api_key, model, base_url = get_provider_config(provider, vision=vision)
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client, model


def trim_history(messages: List[Dict[str, Any]], max_turns: int = 6) -> List[Dict[str, Any]]:
    if not messages:
        return []
    system_msgs = [m for m in messages if m.get("role") == "system"]
    convo_msgs = [m for m in messages if m.get("role") != "system"]
    return system_msgs + convo_msgs[-(max_turns * 2) :]


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    if not (cleaned.startswith("{") or cleaned.startswith("[")):
        obj_start = cleaned.find("{")
        arr_start = cleaned.find("[")
        starts = [i for i in (obj_start, arr_start) if i != -1]
        if starts:
            start = min(starts)
            end_char = "}" if cleaned[start] == "{" else "]"
            end = cleaned.rfind(end_char)
            if end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
    return cleaned


def safe_json_loads(text: str) -> Any:
    return json.loads(strip_code_fences(text))


def _handle_api_exception(exc: Exception, provider: str) -> ProviderError:
    msg = str(exc)
    if isinstance(exc, RateLimitError) or "429" in msg or "rate_limit" in msg.lower() or "quota" in msg.lower():
        return ProviderError(
            f"[{provider.upper()}] Rate limit or free-tier quota exceeded. Wait a moment or switch provider in the sidebar.",
            "rate_limit",
        )
    if isinstance(exc, AuthenticationError) or "401" in msg or "403" in msg or "api key" in msg.lower():
        return ProviderError(
            f"[{provider.upper()}] Invalid or unauthorized API key. Check your .env file.",
            "bad_key",
        )
    return ProviderError(f"[{provider.upper()}] API error: {msg}", "api_error")


def chat(
    provider: str,
    messages: List[Dict[str, Any]],
    stream: bool = False,
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    response_format: Optional[Dict[str, Any]] = None,
    task: str = "chat",
    **params: Any,
) -> Any:
    client, default_model = get_openai_client(provider)
    chosen_model = model or default_model

    kwargs: Dict[str, Any] = {
        "model": chosen_model,
        "messages": messages,
        "temperature": temperature,
        "stream": stream,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if response_format is not None:
        kwargs["response_format"] = response_format
    kwargs.update(params)

    start_t = time.perf_counter()

    if stream:
        try:
            response_stream = client.chat.completions.create(**kwargs)
        except Exception as exc:
            err = _handle_api_exception(exc, provider)
            log_call(provider, chosen_model, task, 0, 0, time.perf_counter() - start_t, False, 0, err.error_type)
            raise err from exc

        def _chunk_generator() -> Generator[str, None, None]:
            collected = []
            try:
                for chunk in response_stream:
                    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        piece = chunk.choices[0].delta.content
                        collected.append(piece)
                        yield piece
                latency = time.perf_counter() - start_t
                approx_out = max(1, len("".join(collected)) // 4)
                approx_in = max(1, sum(len(str(m.get("content", ""))) for m in messages) // 4)
                log_call(provider, chosen_model, f"{task}_stream", approx_in, approx_out, latency, True, 0, "")
            except Exception as exc:
                err = _handle_api_exception(exc, provider)
                log_call(provider, chosen_model, f"{task}_stream", 0, 0, time.perf_counter() - start_t, False, 0, err.error_type)
                raise err from exc

        return _chunk_generator()

    try:
        resp = client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - start_t
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        p_tok = getattr(usage, "prompt_tokens", 0) or 0
        c_tok = getattr(usage, "completion_tokens", 0) or 0
        cost = estimate_cost(chosen_model, p_tok, c_tok)
        log_call(provider, chosen_model, task, p_tok, c_tok, latency, True, 0, "")
        return {
            "content": content,
            "model": chosen_model,
            "provider": provider,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "latency_sec": round(latency, 3),
            "cost_usd": cost,
        }
    except Exception as exc:
        err = _handle_api_exception(exc, provider)
        log_call(provider, chosen_model, task, 0, 0, time.perf_counter() - start_t, False, 0, err.error_type)
        raise err from exc


def gemini_native_structured(
    model_cls: Type[T],
    prompt: str,
    model: Optional[str] = None,
    system_instruction: Optional[str] = None,
) -> Tuple[T, Dict[str, Any]]:
    if not HAS_GOOGLE_GENAI:
        raise ProviderError("google-genai package is not installed.", "missing_dependency")
    api_key, default_model, _ = get_provider_config("gemini")
    chosen_model = model or default_model
    client = genai.Client(api_key=api_key)
    start_t = time.perf_counter()
    try:
        config = genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=model_cls,
            system_instruction=system_instruction,
        )
        resp = client.models.generate_content(model=chosen_model, contents=prompt, config=config)
        latency = time.perf_counter() - start_t
        parsed = model_cls.model_validate_json(resp.text)
        usage = getattr(resp, "usage_metadata", None)
        p_tok = getattr(usage, "prompt_token_count", 0) or 0
        c_tok = getattr(usage, "candidates_token_count", 0) or 0
        meta = {
            "provider": "gemini",
            "model": chosen_model,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "latency_sec": round(latency, 3),
            "cost_usd": estimate_cost(chosen_model, p_tok, c_tok),
            "retries": 0,
        }
        log_call("gemini", chosen_model, f"native_schema:{model_cls.__name__}", p_tok, c_tok, latency, True, 0, "")
        return parsed, meta
    except Exception as exc:
        err = _handle_api_exception(exc, "gemini")
        log_call("gemini", chosen_model, f"native_schema:{model_cls.__name__}", 0, 0, time.perf_counter() - start_t, False, 0, err.error_type)
        raise err from exc


def get_structured(
    provider: str,
    model_cls: Type[T],
    messages: List[Dict[str, Any]],
    max_retries: int = 3,
    model: Optional[str] = None,
    temperature: float = 0.2,
    task: str = "structured",
    use_json_mode: bool = True,
    mock_responses: Optional[List[str]] = None,
) -> Tuple[T, Dict[str, Any]]:
    schema_json = json.dumps(model_cls.model_json_schema(), indent=2)
    system_guard = (
        "You MUST return ONLY a valid JSON object matching this exact JSON Schema. "
        "Do not wrap the JSON in markdown fences or add commentary.\n"
        f"JSON Schema:\n{schema_json}"
    )

    working_messages: List[Dict[str, Any]] = [{"role": "system", "content": system_guard}] + list(messages)
    total_prompt_tok = 0
    total_comp_tok = 0
    total_latency = 0.0
    chosen_model = model or PROVIDER_DEFAULTS.get(provider.lower(), {}).get("default_model", "unknown")
    last_error = ""

    for attempt in range(1, max_retries + 1):
        start_t = time.perf_counter()
        if mock_responses is not None:
            raw_text = mock_responses[min(attempt - 1, len(mock_responses) - 1)]
            latency = time.perf_counter() - start_t
            p_tok, c_tok = 120, 80
        else:
            rf = {"type": "json_object"} if use_json_mode else None
            client, default_model = get_openai_client(provider)
            chosen_model = model or default_model
            try:
                kwargs: Dict[str, Any] = {
                    "model": chosen_model,
                    "messages": working_messages,
                    "temperature": temperature,
                }
                if rf is not None:
                    kwargs["response_format"] = rf
                resp = client.chat.completions.create(**kwargs)
                latency = time.perf_counter() - start_t
                raw_text = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                p_tok = getattr(usage, "prompt_tokens", 0) or 0
                c_tok = getattr(usage, "completion_tokens", 0) or 0
            except Exception as exc:
                err = _handle_api_exception(exc, provider)
                log_call(provider, chosen_model, task, total_prompt_tok, total_comp_tok, total_latency + (time.perf_counter() - start_t), False, attempt - 1, err.error_type)
                raise err from exc

        total_prompt_tok += p_tok
        total_comp_tok += c_tok
        total_latency += latency

        try:
            data = safe_json_loads(raw_text)
            validated = model_cls.model_validate(data)
            retries_used = attempt - 1
            meta = {
                "provider": provider,
                "model": chosen_model,
                "prompt_tokens": total_prompt_tok,
                "completion_tokens": total_comp_tok,
                "total_tokens": total_prompt_tok + total_comp_tok,
                "latency_sec": round(total_latency, 3),
                "cost_usd": estimate_cost(chosen_model, total_prompt_tok, total_comp_tok),
                "attempts": attempt,
                "retries": retries_used,
            }
            if mock_responses is None:
                log_call(provider, chosen_model, task, total_prompt_tok, total_comp_tok, total_latency, True, retries_used, "")
            return validated, meta
        except (json.JSONDecodeError, ValidationError) as val_err:
            last_error = str(val_err)
            working_messages.append({"role": "assistant", "content": raw_text})
            working_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON output failed validation on attempt {attempt}/{max_retries}.\n"
                        f"Error details:\n{last_error}\n\n"
                        "Please fix ALL errors and return ONLY the corrected valid JSON object matching the schema."
                    ),
                }
            )

    if mock_responses is None:
        log_call(provider, chosen_model, task, total_prompt_tok, total_comp_tok, total_latency, False, max_retries, "validation_error")
    raise ProviderError(
        f"Validation failed after {max_retries} attempts for {model_cls.__name__}. Last error: {last_error}",
        "validation_error",
    )


def _encode_image_b64(img_bytes: bytes, mime: str = "image/png") -> str:
    b64 = base64.b64encode(img_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def vision_chat(
    provider: str,
    prompt: str,
    image_bytes_list: List[Tuple[bytes, str]],
    model_cls: Optional[Type[T]] = None,
    max_retries: int = 3,
    model: Optional[str] = None,
    task: str = "vision",
) -> Tuple[Any, Dict[str, Any]]:
    if provider.lower() == "groq" and len(image_bytes_list) > 5:
        raise ProviderError("Groq vision supports a maximum of 5 images per request.", "invalid_request")

    _, default_vision_model, _ = get_provider_config(provider, vision=True)
    chosen_model = model or default_vision_model

    content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img_bytes, mime in image_bytes_list:
        content_parts.append({"type": "image_url", "image_url": {"url": _encode_image_b64(img_bytes, mime)}})
    messages = [{"role": "user", "content": content_parts}]

    if model_cls is not None:
        return get_structured(
            provider=provider,
            model_cls=model_cls,
            messages=messages,
            max_retries=max_retries,
            model=chosen_model,
            temperature=0.1,
            task=task,
            use_json_mode=True,
        )

    res = chat(provider=provider, messages=messages, model=chosen_model, temperature=0.2, task=task)
    return res["content"], res


def make_placeholder_image(message: str, size: Tuple[int, int] = (768, 512)) -> bytes:
    img = Image.new("RGB", size, color=(34, 40, 49))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(16, 16), (size[0] - 16, size[1] - 16)], outline=(238, 108, 77), width=4)
    lines = ["[IMAGE GENERATION PLACEHOLDER]", "", message[:90], message[90:180]]
    y = size[1] // 2 - 50
    for line in lines:
        draw.text((40, y), line, fill=(238, 238, 238))
        y += 28
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_image_cloudflare(
    prompt: str,
    steps: int = 4,
    seed: Optional[int] = None,
    max_retries: int = 3,
    task: str = "image_gen_cloudflare",
) -> Tuple[bytes, Dict[str, Any]]:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    model_id = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip()

    if not account_id or not api_token or account_id.startswith("your_") or api_token.startswith("your_"):
        raise ProviderError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN in .env.", "bad_key")

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_id}"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    payload: Dict[str, Any] = {"prompt": prompt[:2048], "steps": max(1, min(8, steps))}
    if seed is not None:
        payload["seed"] = int(seed)

    last_err = ""
    start_t = time.perf_counter()
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            if resp.status_code == 429:
                raise ProviderError("Cloudflare Workers AI rate limit (429).", "rate_limit")
            if resp.status_code in (401, 403):
                raise ProviderError("Cloudflare Workers AI unauthorized (check token/account ID).", "bad_key")
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "")
            if "application/json" in content_type:
                body = resp.json()
                b64_img = body.get("result", {}).get("image") or body.get("image")
                if not b64_img:
                    raise ProviderError(f"Unexpected Cloudflare response: {str(body)[:200]}", "api_error")
                raw_bytes = base64.b64decode(b64_img)
            else:
                raw_bytes = resp.content

            img = Image.open(io.BytesIO(raw_bytes))
            out_buf = io.BytesIO()
            img.save(out_buf, format="PNG")
            latency = time.perf_counter() - start_t
            log_call("cloudflare", model_id, task, 0, 0, latency, True, attempt - 1, "")
            return out_buf.getvalue(), {
                "provider": "cloudflare",
                "model": model_id,
                "latency_sec": round(latency, 3),
                "retries": attempt - 1,
                "cost_usd": 0.0,
            }
        except ProviderError as pe:
            last_err = str(pe)
            if pe.error_type == "bad_key":
                log_call("cloudflare", model_id, task, 0, 0, time.perf_counter() - start_t, False, attempt - 1, "bad_key")
                raise
        except Exception as exc:
            last_err = str(exc)

        if attempt < max_retries:
            time.sleep(2 ** (attempt - 1))

    latency = time.perf_counter() - start_t
    log_call("cloudflare", model_id, task, 0, 0, latency, False, max_retries, "image_gen_failed")
    raise ProviderError(f"Cloudflare image generation failed after {max_retries} attempts: {last_err}", "image_gen_failed")
