"""Pre- and post-conditions for Evaluation & Calibration Module.

Violations are defects, not transient faults, so they are raised as
non-retryable errors and surface as a degraded (or failed, if critical) stage.
"""

from __future__ import annotations

from qlora_memory_lab.components.evaluation_calibration_module.config import EvaluationCalibrationModuleConfig
from qlora_memory_lab.components.evaluation_calibration_module.errors import EvaluationCalibrationModuleContractViolation
from qlora_memory_lab.components.evaluation_calibration_module.models import EvaluationCalibrationModuleInput


def validate_input(ctx, config: EvaluationCalibrationModuleConfig) -> None:
    if len(ctx.candidates) > config.max_input_candidates:
        raise EvaluationCalibrationModuleContractViolation(
            "too many candidates for evaluation_calibration_module",
            details={"limit": config.max_input_candidates, "received": len(ctx.candidates)},
        )


def validate_output(ctx, before: EvaluationCalibrationModuleInput, config: EvaluationCalibrationModuleConfig) -> None:
    ids = [c.doc_id for c in ctx.candidates]
    if len(ids) != len(set(ids)):
        raise EvaluationCalibrationModuleContractViolation("duplicate candidate ids after evaluation_calibration_module")
    if not config.may_introduce_ids:
        unexpected = set(ids) - set(before.candidate_ids)
        if unexpected:
            raise EvaluationCalibrationModuleContractViolation(
                "evaluation_calibration_module introduced unknown candidates", details={"ids": sorted(unexpected)}
            )
    if config.enforce_sorted_output and not ctx.cache_hit:
        scores = [c.score for c in ctx.candidates]
        if scores != sorted(scores, reverse=True):
            raise EvaluationCalibrationModuleContractViolation("evaluation_calibration_module produced an unsorted ranking")
