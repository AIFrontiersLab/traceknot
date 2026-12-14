"""Evaluation & Calibration Module.

A pipeline to evaluate the fine-tuned model on a hold-out set. Includes tools to measure the 'quantization gap' (performance difference between FP16 and QLoRA).
"""

from qlora_memory_lab.components.evaluation_calibration_module.adapter import ROLE, build
from qlora_memory_lab.components.evaluation_calibration_module.config import CONFIG, EvaluationCalibrationModuleConfig
from qlora_memory_lab.components.evaluation_calibration_module.errors import EvaluationCalibrationModuleError
from qlora_memory_lab.components.evaluation_calibration_module.service import EvaluationCalibrationModuleService

__all__ = ["CONFIG", "ROLE", "build", "EvaluationCalibrationModuleConfig", "EvaluationCalibrationModuleError", "EvaluationCalibrationModuleService"]
