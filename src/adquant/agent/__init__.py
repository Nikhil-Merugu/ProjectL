"""MCP-backed investigative AI assistant for adquant analytics and audit provenance."""

from adquant.agent.investigator import ask_investigator, investigate_question
from adquant.agent.models import (
    AgentAskRequest,
    AgentAskResponse,
    ToolCallProvenance,
    ToolInvocationTrace,
)

__all__ = [
    "AgentAskRequest",
    "AgentAskResponse",
    "ToolCallProvenance",
    "ToolInvocationTrace",
    "ask_investigator",
    "investigate_question",
]
