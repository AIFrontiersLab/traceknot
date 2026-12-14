"""Port and registry adapter for Evaluation & Calibration Module.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.evaluation_calibration_module.config import CONFIG
from qlora_memory_lab.components.evaluation_calibration_module.service import EvaluationCalibrationModuleService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class EvaluationCalibrationModulePort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> EvaluationCalibrationModuleService:
    return EvaluationCalibrationModuleService(services)
