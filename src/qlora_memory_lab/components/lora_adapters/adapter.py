"""Port and registry adapter for LoRA Adapters.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.lora_adapters.config import CONFIG
from qlora_memory_lab.components.lora_adapters.service import LoraAdaptersService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class LoraAdaptersPort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> LoraAdaptersService:
    return LoraAdaptersService(services)
