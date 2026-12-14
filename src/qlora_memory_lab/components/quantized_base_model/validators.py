"""Pre- and post-conditions for Quantized Base Model.

Violations are defects, not transient faults, so they are raised as
non-retryable errors and surface as a degraded (or failed, if critical) stage.
"""

from __future__ import annotations

from qlora_memory_lab.components.quantized_base_model.config import QuantizedBaseModelConfig
from qlora_memory_lab.components.quantized_base_model.errors import QuantizedBaseModelContractViolation
from qlora_memory_lab.components.quantized_base_model.models import QuantizedBaseModelInput


def validate_input(ctx, config: QuantizedBaseModelConfig) -> None:
    if len(ctx.candidates) > config.max_input_candidates:
        raise QuantizedBaseModelContractViolation(
            "too many candidates for quantized_base_model",
            details={"limit": config.max_input_candidates, "received": len(ctx.candidates)},
        )


def validate_output(ctx, before: QuantizedBaseModelInput, config: QuantizedBaseModelConfig) -> None:
    ids = [c.doc_id for c in ctx.candidates]
    if len(ids) != len(set(ids)):
        raise QuantizedBaseModelContractViolation("duplicate candidate ids after quantized_base_model")
    if not config.may_introduce_ids:
        unexpected = set(ids) - set(before.candidate_ids)
        if unexpected:
            raise QuantizedBaseModelContractViolation(
                "quantized_base_model introduced unknown candidates", details={"ids": sorted(unexpected)}
            )
    if config.enforce_sorted_output and not ctx.cache_hit:
        scores = [c.score for c in ctx.candidates]
        if scores != sorted(scores, reverse=True):
            raise QuantizedBaseModelContractViolation("quantized_base_model produced an unsorted ranking")
