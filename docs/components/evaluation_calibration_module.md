# Evaluation & Calibration Module

A pipeline to evaluate the fine-tuned model on a hold-out set. Includes tools to measure the 'quantization gap' (performance difference between FP16 and QLoRA).

| Property | Value |
|---|---|
| Stage | `evaluation_calibration_module` |
| Role | `score` |
| Interface | `process(ctx) -> None` |
| Critical | no |
| Source | `src/qlora_memory_lab/components/evaluation_calibration_module/` |
| Tests | `tests/unit/components/test_component_evaluation_calibration_module.py` |

## Behaviour

Blends upstream prior scores with query-aware relevance and reorders candidates.

## Contract

- Input is bounded by `max_input_candidates`.
- Output contains no duplicate ids.
- Never introduces candidate ids that were not in its input.
- Output is sorted by descending score.

## On failure

Run degrades; fallback restores upstream prior order.

## Metrics

- `component_evaluation_calibration_module_runs_total`
- `component_evaluation_calibration_module_candidates_out` (histogram)
- `component_evaluation_calibration_module_removed_total`
