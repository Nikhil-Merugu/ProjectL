from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SecretStr

ProviderName = Literal["gemini", "openai", "anthropic", "grok", "deterministic"]


class AgentAskRequest(BaseModel):
    """Typed investigative query payload with optional entity context and LLM override."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(min_length=1, max_length=2000)
    snapshot_id: str | None = None
    campaign_id: str | None = None
    sku_id: str | None = None
    search_term: str | None = None
    run_id: str | None = None
    baseline_run_id: str | None = None
    candidate_run_id: str | None = None
    decision_hour: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    start_ts: str | None = None
    end_ts: str | None = None
    threshold_sigma: float = 2.5
    llm_api_key: SecretStr | None = None
    llm_provider: Literal[
        "auto", "openai", "anthropic", "gemini", "grok", "deterministic"
    ] = "auto"
    llm_model: str | None = None


class ToolInvocationTrace(BaseModel):
    """Auditable trace of a single read-only FastMCP tool execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step_index: int = Field(ge=0)
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "error"]
    error_code: str | None = None
    raw_payload: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = Field(ge=0.0)


# Backward-compatible alias for any callers importing ToolCallProvenance.
ToolCallProvenance = ToolInvocationTrace


class AgentAskResponse(BaseModel):
    """Citation-locked response backed exclusively by FastMCP tool traces."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str
    answer: str
    execution_mode: Literal["llm", "deterministic_planner"]
    provider: str = "deterministic_planner"
    model: str | None = None
    tool_traces: list[ToolInvocationTrace] = Field(default_factory=list)
    cited_entities: list[str] = Field(default_factory=list)
    cited_reason_codes: list[str] = Field(default_factory=list)
    cited_currency_amounts: list[str] = Field(default_factory=list)
    cited_decision_ids: list[str] = Field(default_factory=list)
    refusal_or_limitation_flags: list[str] = Field(default_factory=list)
    grounding_gate_triggered: bool = False
    error_code: str | None = None
    request_id: str = Field(default_factory=lambda: str(uuid4()))


class VerifyKeyRequest(BaseModel):
    """Request to validate provider/model selection and run a minimal 1-token key probe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName
    model: str | None = None
    api_key: SecretStr | None = None


class VerifyKeyResponse(BaseModel):
    """Sanitized BYOK verification result; never echoes raw API keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    provider: ProviderName
    model: str
    execution_mode: Literal["llm", "deterministic_planner"]
    message: str
    error_code: str | None = None
    providers_catalog: dict[str, list[str]] = Field(default_factory=dict)
