"""Memory Optimization Layer.

Implements gradient checkpointing (activations recomputed on backward pass) and double quantization (quantizing the quantization constants) to further reduce overhead.
"""

from qlora_memory_lab.components.memory_optimization_layer.adapter import ROLE, build
from qlora_memory_lab.components.memory_optimization_layer.config import CONFIG, MemoryOptimizationLayerConfig
from qlora_memory_lab.components.memory_optimization_layer.errors import MemoryOptimizationLayerError
from qlora_memory_lab.components.memory_optimization_layer.service import MemoryOptimizationLayerService

__all__ = ["CONFIG", "ROLE", "build", "MemoryOptimizationLayerConfig", "MemoryOptimizationLayerError", "MemoryOptimizationLayerService"]
