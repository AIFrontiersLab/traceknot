"""Pre- and post-conditions for LoRA Adapters.

Violations are defects, not transient faults, so they are raised as
non-retryable errors and surface as a degraded (or failed, if critical) stage.
"""

from __future__ import annotations

from qlora_memory_lab.components.lora_adapters.config import LoraAdaptersConfig
from qlora_memory_lab.components.lora_adapters.errors import LoraAdaptersContractViolation
from qlora_memory_lab.components.lora_adapters.models import LoraAdaptersInput


def validate_input(ctx, config: LoraAdaptersConfig) -> None:
    if len(ctx.candidates) > config.max_input_candidates:
        raise LoraAdaptersContractViolation(
            "too many candidates for lora_adapters",
            details={"limit": config.max_input_candidates, "received": len(ctx.candidates)},
        )


def validate_output(ctx, before: LoraAdaptersInput, config: LoraAdaptersConfig) -> None:
    ids = [c.doc_id for c in ctx.candidates]
    if len(ids) != len(set(ids)):
        raise LoraAdaptersContractViolation("duplicate candidate ids after lora_adapters")
    if not config.may_introduce_ids:
        unexpected = set(ids) - set(before.candidate_ids)
        if unexpected:
            raise LoraAdaptersContractViolation(
                "lora_adapters introduced unknown candidates", details={"ids": sorted(unexpected)}
            )
    if config.enforce_sorted_output and not ctx.cache_hit:
        scores = [c.score for c in ctx.candidates]
        if scores != sorted(scores, reverse=True):
            raise LoraAdaptersContractViolation("lora_adapters produced an unsorted ranking")
