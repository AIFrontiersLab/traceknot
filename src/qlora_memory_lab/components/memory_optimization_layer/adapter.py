"""Port and registry adapter for Memory Optimization Layer.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.memory_optimization_layer.config import CONFIG
from qlora_memory_lab.components.memory_optimization_layer.service import MemoryOptimizationLayerService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class MemoryOptimizationLayerPort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> MemoryOptimizationLayerService:
    return MemoryOptimizationLayerService(services)
