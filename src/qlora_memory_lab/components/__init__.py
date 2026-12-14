"""Concept-specific components. Each one specialises a stage role with its own
configuration, validation, metrics, and errors."""

from qlora_memory_lab.components.evaluation_calibration_module import adapter as _evaluation_calibration_module
from qlora_memory_lab.components.lora_adapters import adapter as _lora_adapters
from qlora_memory_lab.components.memory_optimization_layer import adapter as _memory_optimization_layer
from qlora_memory_lab.components.quantized_base_model import adapter as _quantized_base_model
from qlora_memory_lab.components.ranking_cache import adapter as _ranking_cache
from qlora_memory_lab.components.token_budget_governor import adapter as _token_budget_governor

COMPONENT_FACTORIES = {
    "quantized_base_model": (_quantized_base_model.ROLE, _quantized_base_model.build),
    "lora_adapters": (_lora_adapters.ROLE, _lora_adapters.build),
    "memory_optimization_layer": (_memory_optimization_layer.ROLE, _memory_optimization_layer.build),
    "evaluation_calibration_module": (_evaluation_calibration_module.ROLE, _evaluation_calibration_module.build),
    "ranking_cache": (_ranking_cache.ROLE, _ranking_cache.build),
    "token_budget_governor": (_token_budget_governor.ROLE, _token_budget_governor.build),
}
