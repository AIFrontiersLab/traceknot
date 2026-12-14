"""Errors raised by Evaluation & Calibration Module. They are ``StageError`` subclasses so the
orchestrator applies its standard retry, breaker, and fallback semantics."""

from __future__ import annotations

from qlora_memory_lab.kernel.errors import StageError


class EvaluationCalibrationModuleError(StageError):
    code = "evaluation_calibration_module_error"

    def __init__(self, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        super().__init__("evaluation_calibration_module", message, retryable=retryable, details=details)


class EvaluationCalibrationModuleContractViolation(EvaluationCalibrationModuleError):
    code = "evaluation_calibration_module_contract_violation"
