"""Static configuration for the Memory Optimization Layer component."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryOptimizationLayerConfig:
    name: str = "memory_optimization_layer"
    display_name: str = 'Memory Optimization Layer'
    role: str = "enrich"
    interface: str = 'process(ctx) -> None'
    responsibility: str = 'Implements gradient checkpointing (activations recomputed on backward pass) and double quantization (quantizing the quantization constants) to further reduce overhead.'
    max_input_candidates: int = 10_000
    may_introduce_ids: bool = False
    enforce_sorted_output: bool = False


CONFIG = MemoryOptimizationLayerConfig()
