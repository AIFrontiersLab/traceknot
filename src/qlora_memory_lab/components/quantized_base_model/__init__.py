"""Quantized Base Model.

The pre-trained LLM weights are loaded in 4-bit NormalFloat (NF4) precision. This reduces memory footprint by ~75% compared to FP16/BF16. These weights are frozen during training.
"""

from qlora_memory_lab.components.quantized_base_model.adapter import ROLE, build
from qlora_memory_lab.components.quantized_base_model.config import CONFIG, QuantizedBaseModelConfig
from qlora_memory_lab.components.quantized_base_model.errors import QuantizedBaseModelError
from qlora_memory_lab.components.quantized_base_model.service import QuantizedBaseModelService

__all__ = ["CONFIG", "ROLE", "build", "QuantizedBaseModelConfig", "QuantizedBaseModelError", "QuantizedBaseModelService"]
