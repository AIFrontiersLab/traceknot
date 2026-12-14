# Quantized Base Model

The pre-trained LLM weights are loaded in 4-bit NormalFloat (NF4) precision. This reduces memory footprint by ~75% compared to FP16/BF16. These weights are frozen during training.

| Property | Value |
|---|---|
| Stage | `quantized_base_model` |
| Role | `score` |
| Interface | `process(ctx) -> None` |
| Critical | no |
| Source | `src/qlora_memory_lab/components/quantized_base_model/` |
| Tests | `tests/unit/components/test_component_quantized_base_model.py` |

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

- `component_quantized_base_model_runs_total`
- `component_quantized_base_model_candidates_out` (histogram)
- `component_quantized_base_model_removed_total`
