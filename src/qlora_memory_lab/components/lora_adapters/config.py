"""Static configuration for the LoRA Adapters component."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoraAdaptersConfig:
    name: str = "lora_adapters"
    display_name: str = 'LoRA Adapters'
    role: str = "ingest"
    interface: str = 'process(ctx) -> None'
    responsibility: str = 'Low-rank matrices (A and B) are injected into attention layers (query, key, value, output). Only these adapter weights are trained in FP16/BF16.'
    max_input_candidates: int = 10_000
    may_introduce_ids: bool = True
    enforce_sorted_output: bool = False


CONFIG = LoraAdaptersConfig()
