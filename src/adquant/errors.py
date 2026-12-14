from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    INVALID_INPUT = "INVALID_INPUT"
    NOT_FOUND = "NOT_FOUND"
    UNAUTHORIZED = "UNAUTHORIZED"
    AMBIGUOUS_ATTRIBUTION = "AMBIGUOUS_ATTRIBUTION"
    INCOMPATIBLE_RUNS = "INCOMPATIBLE_RUNS"
    EXECUTION_CONFLICT = "EXECUTION_CONFLICT"
    SNAPSHOT_INCOMPLETE = "SNAPSHOT_INCOMPLETE"
    DEPENDENCY_UNAVAILABLE = "DEPENDENCY_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class AdquantError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.retryable = retryable

    def to_payload(self, request_id: str) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code.value,
                "message": self.message,
                "details": self.details,
                "retryable": self.retryable,
                "request_id": request_id,
            }
        }
