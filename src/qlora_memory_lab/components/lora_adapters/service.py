"""LoRA Adapters service.

Role: ``ingest``. Validates, normalises, de-duplicates, and bounds the incoming candidate set.

Responsibility (from the architecture specification):
    Low-rank matrices (A and B) are injected into attention layers (query, key, value, output). Only these adapter weights are trained in FP16/BF16.

The service specialises :class:`IngestStage` and wraps it with this
component's contract checks, metrics, and per-run report.
"""

from __future__ import annotations

from qlora_memory_lab.components.lora_adapters.config import CONFIG, LoraAdaptersConfig
from qlora_memory_lab.components.lora_adapters.models import LoraAdaptersInput, LoraAdaptersReport
from qlora_memory_lab.components.lora_adapters.validators import validate_input, validate_output
from qlora_memory_lab.stages.ingest import IngestStage

METRIC_PREFIX = "component_lora_adapters"
RUNS = f"{METRIC_PREFIX}_runs_total"
CANDIDATES_OUT = f"{METRIC_PREFIX}_candidates_out"
REMOVED = f"{METRIC_PREFIX}_removed_total"


def record_metrics(metrics, report: LoraAdaptersReport) -> None:
    if metrics is None:
        return
    metrics.inc(RUNS)
    metrics.observe(CANDIDATES_OUT, report.candidates_out)
    if report.removed:
        metrics.inc(REMOVED, len(report.removed))


class LoraAdaptersService(IngestStage):
    def __init__(self, services, config: LoraAdaptersConfig = CONFIG) -> None:
        super().__init__(config.name, services, description=config.responsibility)
        self.config = config

    def process(self, ctx) -> None:
        validate_input(ctx, self.config)
        before = LoraAdaptersInput.from_context(ctx)
        super().process(ctx)
        if ctx.halted and not ctx.candidates:
            report = LoraAdaptersReport.diff(self.name, before, [], halted=True)
        else:
            validate_output(ctx, before, self.config)
            report = LoraAdaptersReport.diff(self.name, before, [c.doc_id for c in ctx.candidates])
        ctx.metadata.setdefault("reports", {})[self.name] = report.to_dict()
        record_metrics(self.services.metrics, report)

    def describe(self) -> dict:
        info = super().describe()
        info.update({"display_name": self.config.display_name, "interface": self.config.interface})
        return info
