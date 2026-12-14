"""Stage catalog for QLoRA Memory Lab.

Declares the default stage order and registers every built-in and component stage
with the plugin registry. Imports of stage classes are deferred so configuration
modules can read ``DEFAULT_STAGE_ORDER`` without import cycles.
"""

from __future__ import annotations

DEFAULT_STAGE_ORDER = [
    "lora_adapters",
    "corpus_retrieval",
    "memory_optimization_layer",
    "ranking_cache",
    "quantized_base_model",
    "evaluation_calibration_module",
    "graceful_fallback",
    "access_policy",
    "token_budget_governor",
    "answer_assembly",
]

BUILTINS = {
    "intake": "ingest",
    "corpus_retrieval": "retrieve",
    "relevance_scoring": "score",
    "access_policy": "policy",
    "graceful_fallback": "fallback",
    "answer_assembly": "answer",
}

COMPONENTS = [
    {"name": 'Quantized Base Model', "slug": "quantized_base_model", "role": "score", "origin": "spec"},
    {"name": 'LoRA Adapters', "slug": "lora_adapters", "role": "ingest", "origin": "spec"},
    {"name": 'Memory Optimization Layer', "slug": "memory_optimization_layer", "role": "enrich", "origin": "spec"},
    {"name": 'Evaluation & Calibration Module', "slug": "evaluation_calibration_module", "role": "score", "origin": "spec"},
    {"name": 'Ranking Cache', "slug": "ranking_cache", "role": "cache", "origin": "padded"},
    {"name": 'Token Budget Governor', "slug": "token_budget_governor", "role": "budget", "origin": "padded"},
]


def register_all(registry) -> None:
    from qlora_memory_lab.components import COMPONENT_FACTORIES
    from qlora_memory_lab.stages import ROLE_CLASSES

    for name, role in BUILTINS.items():
        cls = ROLE_CLASSES[role]
        registry.register(name, role, lambda services, cls=cls, name=name: cls(name, services), source="builtin")
    for name, (role, factory) in COMPONENT_FACTORIES.items():
        registry.register(name, role, factory, source="component")
