"""Errors raised by Memory Optimization Layer. They are ``StageError`` subclasses so the
orchestrator applies its standard retry, breaker, and fallback semantics."""

from __future__ import annotations

from qlora_memory_lab.kernel.errors import StageError


class MemoryOptimizationLayerError(StageError):
    code = "memory_optimization_layer_error"

    def __init__(self, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        super().__init__("memory_optimization_layer", message, retryable=retryable, details=details)


class MemoryOptimizationLayerContractViolation(MemoryOptimizationLayerError):
    code = "memory_optimization_layer_contract_violation"
