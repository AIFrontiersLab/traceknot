"""Evaluation & Calibration Module service.

Role: ``score``. Blends upstream prior scores with query-aware relevance and reorders candidates.

Responsibility (from the architecture specification):
    A pipeline to evaluate the fine-tuned model on a hold-out set. Includes tools to measure the 'quantization gap' (performance difference between FP16 and QLoRA).

The service specialises :class:`ScoreStage` and wraps it with this
component's contract checks, metrics, and per-run report.
"""

from __future__ import annotations

from qlora_memory_lab.components.evaluation_calibration_module.config import CONFIG, EvaluationCalibrationModuleConfig
from qlora_memory_lab.components.evaluation_calibration_module.models import EvaluationCalibrationModuleInput, EvaluationCalibrationModuleReport
from qlora_memory_lab.components.evaluation_calibration_module.validators import validate_input, validate_output
from qlora_memory_lab.stages.score import ScoreStage

METRIC_PREFIX = "component_evaluation_calibration_module"
RUNS = f"{METRIC_PREFIX}_runs_total"
CANDIDATES_OUT = f"{METRIC_PREFIX}_candidates_out"
REMOVED = f"{METRIC_PREFIX}_removed_total"


def record_metrics(metrics, report: EvaluationCalibrationModuleReport) -> None:
    if metrics is None:
        return
    metrics.inc(RUNS)
    metrics.observe(CANDIDATES_OUT, report.candidates_out)
    if report.removed:
        metrics.inc(REMOVED, len(report.removed))


class EvaluationCalibrationModuleService(ScoreStage):
    def __init__(self, services, config: EvaluationCalibrationModuleConfig = CONFIG) -> None:
        super().__init__(config.name, services, description=config.responsibility)
        self.config = config

    def process(self, ctx) -> None:
        validate_input(ctx, self.config)
        before = EvaluationCalibrationModuleInput.from_context(ctx)
        super().process(ctx)
        if ctx.halted and not ctx.candidates:
            report = EvaluationCalibrationModuleReport.diff(self.name, before, [], halted=True)
        else:
            validate_output(ctx, before, self.config)
            report = EvaluationCalibrationModuleReport.diff(self.name, before, [c.doc_id for c in ctx.candidates])
        ctx.metadata.setdefault("reports", {})[self.name] = report.to_dict()
        record_metrics(self.services.metrics, report)

    def describe(self) -> dict:
        info = super().describe()
        info.update({"display_name": self.config.display_name, "interface": self.config.interface})
        return info
