"""Port and registry adapter for Quantized Base Model.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.quantized_base_model.config import CONFIG
from qlora_memory_lab.components.quantized_base_model.service import QuantizedBaseModelService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class QuantizedBaseModelPort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> QuantizedBaseModelService:
    return QuantizedBaseModelService(services)
