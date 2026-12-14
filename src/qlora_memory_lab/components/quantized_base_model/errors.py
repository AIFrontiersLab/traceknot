"""Errors raised by Quantized Base Model. They are ``StageError`` subclasses so the
orchestrator applies its standard retry, breaker, and fallback semantics."""

from __future__ import annotations

from qlora_memory_lab.kernel.errors import StageError


class QuantizedBaseModelError(StageError):
    code = "quantized_base_model_error"

    def __init__(self, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        super().__init__("quantized_base_model", message, retryable=retryable, details=details)


class QuantizedBaseModelContractViolation(QuantizedBaseModelError):
    code = "quantized_base_model_contract_violation"
