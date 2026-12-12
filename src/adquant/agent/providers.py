from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from adquant.agent.models import ProviderName, VerifyKeyResponse
from adquant.errors import AdquantError, ErrorCode

LlmProviderName = Literal["gemini", "openai", "anthropic", "grok"]

PROVIDER_MODELS: dict[ProviderName, tuple[str, ...]] = {
    "gemini": ("gemini-3.5-flash-lite", "gemini-2.5-pro", "gemini-2.5-flash"),
    "openai": ("gpt-4.1", "o4-mini", "gpt-4o"),
    "anthropic": ("claude-sonnet-4-5", "claude-haiku-4-5"),
    "grok": ("grok-3", "grok-3-mini"),
    "deterministic": ("deterministic-v1",),
}

DEFAULT_PROVIDER_MODEL: dict[ProviderName, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4.1",
    "anthropic": "claude-sonnet-4-5",
    "grok": "grok-3-mini",
    "deterministic": "deterministic-v1",
}

PROVIDER_DISPLAY_NAMES: dict[ProviderName, str] = {
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "anthropic": "Anthropic Claude",
    "grok": "xAI Grok",
    "deterministic": "Offline Deterministic Mode",
}

_OPENAI_COMPAT_ENDPOINTS: dict[Literal["openai", "grok"], str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "grok": "https://api.x.ai/v1/chat/completions",
}

_ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1/messages"

_SYSTEM_PROMPT = (
    "You are Clara, an auditable Amazon Ads analyst backed strictly by read-only MCP "
    "tools. Cite only exact numbers, currency amounts, percentages, and reason codes "
    "returned by tool responses. Never invent TACOS or counterfactual profit projections. "
    "If AMBIGUOUS_ATTRIBUTION occurs, ask the user for campaign_id or run_id."
)

_SECRET_PATTERN_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9\-._~+/]+=*|AIza[0-9A-Za-z\-_]{10,}|"
    r"sk-(?:ant-)?[A-Za-z0-9\-_]{8,}|xai-[A-Za-z0-9\-_]{8,}|key=[A-Za-z0-9\-_]{8,})"
)


@dataclass(frozen=True, slots=True)
class ProviderToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ProviderTurnResult:
    text: str
    tool_calls: list[ProviderToolCall]
    assistant_message: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResultMessage:
    call_id: str
    name: str
    payload: dict[str, Any]


def get_providers_catalog() -> dict[str, list[str]]:
    return {provider: list(models) for provider, models in PROVIDER_MODELS.items()}


def sanitize_secret_text(text: str, raw_secret: str | None = None) -> str:
    """Remove raw API key values and common credential token patterns from messages."""
    cleaned = text
    if raw_secret:
        stripped = raw_secret.strip()
        if stripped:
            cleaned = cleaned.replace(stripped, "[REDACTED]")
    cleaned = _SECRET_PATTERN_RE.sub("[REDACTED]", cleaned)
    return cleaned


def validate_provider_model(provider: ProviderName, model: str | None) -> str:
    """Resolve default or validate explicit model pairing against the supported registry."""
    allowed = PROVIDER_MODELS.get(provider)
    if allowed is None:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Unsupported LLM provider '{provider}'",
            details={"provider": provider, "supported": sorted(PROVIDER_MODELS)},
        )
    if model is None or not model.strip():
        return DEFAULT_PROVIDER_MODEL[provider]
    candidate = model.strip()
    if candidate not in allowed:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Model '{candidate}' is not supported for provider '{provider}'",
            details={"provider": provider, "model": candidate, "allowed": list(allowed)},
        )
    return candidate


def resolve_provider_from_hint(
    *,
    requested_provider: str | None,
    settings_provider: str | None,
    api_key: str,
) -> LlmProviderName:
    """Select LLM provider deterministically from explicit choice or key prefix."""
    for candidate in (requested_provider, settings_provider):
        if candidate in {"gemini", "openai", "anthropic", "grok"}:
            return candidate  # type: ignore[return-value]
    if api_key.startswith("sk-ant-"):
        return "anthropic"
    if api_key.startswith("AIza"):
        return "gemini"
    if api_key.startswith("xai-"):
        return "grok"
    return "openai"


def build_openai_compat_request(
    *,
    provider: Literal["openai", "grok"],
    model: str,
    api_key: str,
    messages: list[dict[str, Any]],
    mcp_tools: list[Any],
    max_tokens: int | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.inputSchema,
            },
        }
        for t in mcp_tools
    ]
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if model != "o4-mini":
        body["temperature"] = 0.0
    if tools:
        body["tools"] = tools
    if max_tokens is not None:
        key = "max_completion_tokens" if model == "o4-mini" else "max_tokens"
        body[key] = max_tokens
    return (
        _OPENAI_COMPAT_ENDPOINTS[provider],
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        body,
    )


def parse_openai_compat_response(data: dict[str, Any]) -> ProviderTurnResult:
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise AdquantError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            "Upstream LLM returned empty choices",
            retryable=True,
        )
    msg = dict(choices[0].get("message") or {})
    raw_calls = msg.get("tool_calls") or []
    calls: list[ProviderToolCall] = []
    for tc in raw_calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise AdquantError(
                    ErrorCode.DEPENDENCY_UNAVAILABLE,
                    "Upstream LLM returned malformed JSON tool arguments",
                    retryable=True,
                ) from exc
            if not isinstance(parsed_args, dict):
                parsed_args = {}
        else:
            parsed_args = dict(raw_args)
        calls.append(
            ProviderToolCall(
                call_id=str(tc.get("id") or f"call_{len(calls)}"),
                name=str(fn.get("name") or ""),
                arguments=parsed_args,
            )
        )
    return ProviderTurnResult(
        text=str(msg.get("content") or "").strip(),
        tool_calls=calls,
        assistant_message=msg,
    )


def build_anthropic_request(
    *,
    model: str,
    api_key: str,
    messages: list[dict[str, Any]],
    mcp_tools: list[Any],
    max_tokens: int = 1024,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    tools = [
        {
            "name": t.name,
            "description": t.description or "",
            "input_schema": t.inputSchema,
        }
        for t in mcp_tools
    ]
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "system": _SYSTEM_PROMPT,
        "messages": messages,
    }
    if tools:
        body["tools"] = tools
    return (
        _ANTHROPIC_ENDPOINT,
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        body,
    )


def parse_anthropic_response(data: dict[str, Any]) -> ProviderTurnResult:
    blocks = list(data.get("content") or [])
    tool_calls: list[ProviderToolCall] = []
    text_parts: list[str] = []
    for blk in blocks:
        if blk.get("type") == "tool_use":
            tool_calls.append(
                ProviderToolCall(
                    call_id=str(blk.get("id") or f"toolu_{len(tool_calls)}"),
                    name=str(blk.get("name") or ""),
                    arguments=dict(blk.get("input") or {}),
                )
            )
        elif blk.get("type") == "text":
            text_parts.append(str(blk.get("text") or ""))
    return ProviderTurnResult(
        text="\n".join(text_parts).strip(),
        tool_calls=tool_calls,
        assistant_message={"role": "assistant", "content": blocks},
    )


def _sanitize_schema_for_gemini(
    schema: Any,
    defs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strip JSON-Schema keywords rejected by Gemini v1beta functionDeclarations."""
    if not isinstance(schema, dict):
        return {"type": "object"}

    local_defs = defs if defs is not None else schema.get("$defs")
    if not isinstance(local_defs, dict):
        local_defs = {}

    if "$ref" in schema and isinstance(schema["$ref"], str):
        ref_name = schema["$ref"].rsplit("/", 1)[-1]
        if ref_name in local_defs:
            return _sanitize_schema_for_gemini(local_defs[ref_name], local_defs)

    out: dict[str, Any] = {}
    if isinstance(schema.get("description"), str) and schema["description"]:
        out["description"] = schema["description"]

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        non_null = [
            sub
            for sub in schema["anyOf"]
            if not (isinstance(sub, dict) and sub.get("type") == "null")
        ]
        has_null = len(non_null) < len(schema["anyOf"])
        chosen = non_null[0] if non_null else {"type": "string"}
        sanitized = _sanitize_schema_for_gemini(chosen, local_defs)
        out.update(sanitized)
        if has_null:
            out["nullable"] = True
        return out

    schema_type = schema.get("type")
    if isinstance(schema_type, str) and schema_type != "null":
        out["type"] = schema_type
    elif isinstance(schema_type, list):
        non_null_types = [t for t in schema_type if t != "null"]
        out["type"] = non_null_types[0] if non_null_types else "string"
        if "null" in schema_type:
            out["nullable"] = True

    if isinstance(schema.get("enum"), list):
        out["enum"] = list(schema["enum"])

    if "items" in schema:
        out["items"] = _sanitize_schema_for_gemini(schema["items"], local_defs)

    if isinstance(schema.get("properties"), dict):
        out["properties"] = {
            str(k): _sanitize_schema_for_gemini(v, local_defs)
            for k, v in schema["properties"].items()
        }
        if "type" not in out:
            out["type"] = "object"

    if isinstance(schema.get("required"), list) and schema["required"]:
        out["required"] = [str(r) for r in schema["required"]]

    if "type" not in out:
        out["type"] = "string"
    return out


def build_gemini_request(
    *,
    model: str,
    api_key: str,
    contents: list[dict[str, Any]],
    mcp_tools: list[Any],
    max_output_tokens: int | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    gen_cfg: dict[str, Any] = {"temperature": 0.0}
    if max_output_tokens is not None:
        gen_cfg["maxOutputTokens"] = max_output_tokens
    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    if mcp_tools:
        body["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "parameters": _sanitize_schema_for_gemini(t.inputSchema),
                    }
                    for t in mcp_tools
                ]
            }
        ]
    return (
        url,
        {"x-goog-api-key": api_key, "Content-Type": "application/json"},
        body,
    )


def parse_gemini_response(data: dict[str, Any]) -> ProviderTurnResult:
    candidates = data.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        raise AdquantError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            "Gemini returned empty candidates",
            retryable=True,
        )
    content = dict(candidates[0].get("content") or {})
    parts = list(content.get("parts") or [])
    tool_calls: list[ProviderToolCall] = []
    text_parts: list[str] = []
    for p in parts:
        if "functionCall" in p:
            fc = p["functionCall"] or {}
            tool_calls.append(
                ProviderToolCall(
                    call_id=f"gem_{len(tool_calls)}",
                    name=str(fc.get("name") or ""),
                    arguments=dict(fc.get("args") or {}),
                )
            )
        elif "text" in p:
            text_parts.append(str(p.get("text") or ""))
    return ProviderTurnResult(
        text="\n".join(text_parts).strip(),
        tool_calls=tool_calls,
        assistant_message=content,
    )


def init_conversation(
    provider: LlmProviderName, user_payload: dict[str, Any]
) -> list[dict[str, Any]]:
    payload_str = json.dumps(user_payload)
    if provider in {"openai", "grok"}:
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": payload_str},
        ]
    if provider == "anthropic":
        return [{"role": "user", "content": payload_str}]
    return [{"role": "user", "parts": [{"text": payload_str}]}]


def append_tool_results(
    provider: LlmProviderName,
    history: list[dict[str, Any]],
    assistant_message: dict[str, Any],
    results: list[ToolResultMessage],
) -> None:
    history.append(assistant_message)
    if provider in {"openai", "grok"}:
        for res in results:
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": res.call_id,
                    "content": json.dumps(res.payload),
                }
            )
    elif provider == "anthropic":
        history.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": res.call_id,
                        "content": json.dumps(res.payload),
                    }
                    for res in results
                ],
            }
        )
    else:
        history.append(
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": res.name,
                            "response": res.payload,
                        }
                    }
                    for res in results
                ],
            }
        )


async def invoke_provider_turn(
    *,
    http: httpx.AsyncClient,
    provider: LlmProviderName,
    model: str,
    api_key: str,
    history: list[dict[str, Any]],
    mcp_tools: list[Any],
) -> ProviderTurnResult:
    """Execute one HTTP turn against Gemini, OpenAI, Anthropic, or Grok."""
    if provider in {"openai", "grok"}:
        url, headers, body = build_openai_compat_request(
            provider=provider,  # type: ignore[arg-type]
            model=model,
            api_key=api_key,
            messages=history,
            mcp_tools=mcp_tools,
        )
        parser = parse_openai_compat_response
    elif provider == "anthropic":
        url, headers, body = build_anthropic_request(
            model=model,
            api_key=api_key,
            messages=history,
            mcp_tools=mcp_tools,
        )
        parser = parse_anthropic_response
    else:
        url, headers, body = build_gemini_request(
            model=model,
            api_key=api_key,
            contents=history,
            mcp_tools=mcp_tools,
        )
        parser = parse_gemini_response

    try:
        resp = await http.post(url, headers=headers, json=body)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        sanitized = sanitize_secret_text(exc.response.text[:240], api_key)
        if code in {401, 403}:
            raise AdquantError(
                ErrorCode.UNAUTHORIZED,
                f"{PROVIDER_DISPLAY_NAMES[provider]} authentication failed (HTTP {code})",
                details={"provider": provider, "status_code": code},
            ) from exc
        raise AdquantError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            f"{PROVIDER_DISPLAY_NAMES[provider]} HTTP {code}: {sanitized}",
            details={"provider": provider, "status_code": code},
            retryable=True,
        ) from exc
    except Exception as exc:
        sanitized = sanitize_secret_text(str(exc), api_key)
        raise AdquantError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            f"{PROVIDER_DISPLAY_NAMES[provider]} request failed: {sanitized}",
            details={"provider": provider},
            retryable=True,
        ) from exc

    return parser(resp.json())


async def verify_provider_key(
    *,
    provider: ProviderName,
    model: str | None = None,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> VerifyKeyResponse:
    """Validate provider/model pairing and run a minimal 1-token capability probe."""
    resolved_model = validate_provider_model(provider, model)
    catalog = get_providers_catalog()

    if provider == "deterministic":
        return VerifyKeyResponse(
            valid=True,
            provider="deterministic",
            model=resolved_model,
            execution_mode="deterministic_planner",
            message="Offline deterministic mode enabled (no API key required).",
            providers_catalog=catalog,
        )

    secret = (api_key or "").strip()
    if not secret:
        return VerifyKeyResponse(
            valid=False,
            provider=provider,
            model=resolved_model,
            execution_mode="llm",
            error_code=ErrorCode.UNAUTHORIZED.value,
            message=f"An API key is required to verify {PROVIDER_DISPLAY_NAMES[provider]}.",
            providers_catalog=catalog,
        )

    probe_prompt = "Reply with OK."
    if provider in {"openai", "grok"}:
        url, headers, body = build_openai_compat_request(
            provider=provider,  # type: ignore[arg-type]
            model=resolved_model,
            api_key=secret,
            messages=[{"role": "user", "content": probe_prompt}],
            mcp_tools=[],
            max_tokens=1,
        )
    elif provider == "anthropic":
        url, headers, body = build_anthropic_request(
            model=resolved_model,
            api_key=secret,
            messages=[{"role": "user", "content": probe_prompt}],
            mcp_tools=[],
            max_tokens=1,
        )
    else:
        url, headers, body = build_gemini_request(
            model=resolved_model,
            api_key=secret,
            contents=[{"role": "user", "parts": [{"text": probe_prompt}]}],
            mcp_tools=[],
            max_output_tokens=1,
        )

    async with httpx.AsyncClient(timeout=15.0, transport=transport) as http:
        try:
            resp = await http.post(url, headers=headers, json=body)
        except Exception as exc:
            sanitized = sanitize_secret_text(str(exc), secret)
            return VerifyKeyResponse(
                valid=False,
                provider=provider,
                model=resolved_model,
                execution_mode="llm",
                error_code=ErrorCode.DEPENDENCY_UNAVAILABLE.value,
                message=f"Probe network failure for {provider}: {sanitized}",
                providers_catalog=catalog,
            )

    if resp.status_code in {401, 403}:
        return VerifyKeyResponse(
            valid=False,
            provider=provider,
            model=resolved_model,
            execution_mode="llm",
            error_code=ErrorCode.UNAUTHORIZED.value,
            message=(
                f"{PROVIDER_DISPLAY_NAMES[provider]} rejected the API key "
                f"(HTTP {resp.status_code})."
            ),
            providers_catalog=catalog,
        )

    if resp.status_code >= 400:
        sanitized_body = sanitize_secret_text(resp.text[:200], secret)
        return VerifyKeyResponse(
            valid=False,
            provider=provider,
            model=resolved_model,
            execution_mode="llm",
            error_code=ErrorCode.DEPENDENCY_UNAVAILABLE.value,
            message=(
                f"{PROVIDER_DISPLAY_NAMES[provider]} probe returned HTTP "
                f"{resp.status_code}: {sanitized_body}"
            ),
            providers_catalog=catalog,
        )

    return VerifyKeyResponse(
        valid=True,
        provider=provider,
        model=resolved_model,
        execution_mode="llm",
        message=(
            f"Verified {PROVIDER_DISPLAY_NAMES[provider]} model '{resolved_model}' "
            "(key held strictly in browser sessionStorage; zero server persistence)."
        ),
        providers_catalog=catalog,
    )
