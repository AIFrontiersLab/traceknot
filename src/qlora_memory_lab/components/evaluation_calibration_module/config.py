"""Static configuration for the Evaluation & Calibration Module component."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationCalibrationModuleConfig:
    name: str = "evaluation_calibration_module"
    display_name: str = 'Evaluation & Calibration Module'
    role: str = "score"
    interface: str = 'process(ctx) -> None'
    responsibility: str = "A pipeline to evaluate the fine-tuned model on a hold-out set. Includes tools to measure the 'quantization gap' (performance difference between FP16 and QLoRA)."
    max_input_candidates: int = 10_000
    may_introduce_ids: bool = False
    enforce_sorted_output: bool = True


CONFIG = EvaluationCalibrationModuleConfig()
