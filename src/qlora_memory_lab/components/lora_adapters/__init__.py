"""LoRA Adapters.

Low-rank matrices (A and B) are injected into attention layers (query, key, value, output). Only these adapter weights are trained in FP16/BF16.
"""

from qlora_memory_lab.components.lora_adapters.adapter import ROLE, build
from qlora_memory_lab.components.lora_adapters.config import CONFIG, LoraAdaptersConfig
from qlora_memory_lab.components.lora_adapters.errors import LoraAdaptersError
from qlora_memory_lab.components.lora_adapters.service import LoraAdaptersService

__all__ = ["CONFIG", "ROLE", "build", "LoraAdaptersConfig", "LoraAdaptersError", "LoraAdaptersService"]
