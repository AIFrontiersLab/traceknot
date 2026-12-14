"""Quantized Base Model service.

Role: ``score``. Blends upstream prior scores with query-aware relevance and reorders candidates.

Responsibility (from the architecture specification):
    The pre-trained LLM weights are loaded in 4-bit NormalFloat (NF4) precision. This reduces memory footprint by ~75% compared to FP16/BF16. These weights are frozen during training.

The service specialises :class:`ScoreStage` and wraps it with this
component's contract checks, metrics, and per-run report.
"""

from __future__ import annotations

from qlora_memory_lab.components.quantized_base_model.config import CONFIG, QuantizedBaseModelConfig
from qlora_memory_lab.components.quantized_base_model.models import QuantizedBaseModelInput, QuantizedBaseModelReport
from qlora_memory_lab.components.quantized_base_model.validators import validate_input, validate_output
from qlora_memory_lab.stages.score import ScoreStage

METRIC_PREFIX = "component_quantized_base_model"
RUNS = f"{METRIC_PREFIX}_runs_total"
CANDIDATES_OUT = f"{METRIC_PREFIX}_candidates_out"
REMOVED = f"{METRIC_PREFIX}_removed_total"


def record_metrics(metrics, report: QuantizedBaseModelReport) -> None:
    if metrics is None:
        return
    metrics.inc(RUNS)
    metrics.observe(CANDIDATES_OUT, report.candidates_out)
    if report.removed:
        metrics.inc(REMOVED, len(report.removed))


class QuantizedBaseModelService(ScoreStage):
    def __init__(self, services, config: QuantizedBaseModelConfig = CONFIG) -> None:
        super().__init__(config.name, services, description=config.responsibility)
        self.config = config

    def process(self, ctx) -> None:
        validate_input(ctx, self.config)
        before = QuantizedBaseModelInput.from_context(ctx)
        super().process(ctx)
        if ctx.halted and not ctx.candidates:
            report = QuantizedBaseModelReport.diff(self.name, before, [], halted=True)
        else:
            validate_output(ctx, before, self.config)
            report = QuantizedBaseModelReport.diff(self.name, before, [c.doc_id for c in ctx.candidates])
        ctx.metadata.setdefault("reports", {})[self.name] = report.to_dict()
        record_metrics(self.services.metrics, report)

    def describe(self) -> dict:
        info = super().describe()
        info.update({"display_name": self.config.display_name, "interface": self.config.interface})
        return info
