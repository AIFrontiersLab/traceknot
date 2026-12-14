"""Errors raised by LoRA Adapters. They are ``StageError`` subclasses so the
orchestrator applies its standard retry, breaker, and fallback semantics."""

from __future__ import annotations

from qlora_memory_lab.kernel.errors import StageError


class LoraAdaptersError(StageError):
    code = "lora_adapters_error"

    def __init__(self, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        super().__init__("lora_adapters", message, retryable=retryable, details=details)


class LoraAdaptersContractViolation(LoraAdaptersError):
    code = "lora_adapters_contract_violation"
