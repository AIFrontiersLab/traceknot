"""Static configuration for the Quantized Base Model component."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuantizedBaseModelConfig:
    name: str = "quantized_base_model"
    display_name: str = 'Quantized Base Model'
    role: str = "score"
    interface: str = 'process(ctx) -> None'
    responsibility: str = 'The pre-trained LLM weights are loaded in 4-bit NormalFloat (NF4) precision. This reduces memory footprint by ~75% compared to FP16/BF16. These weights are frozen during training.'
    max_input_candidates: int = 10_000
    may_introduce_ids: bool = False
    enforce_sorted_output: bool = True


CONFIG = QuantizedBaseModelConfig()
