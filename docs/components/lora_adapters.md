# LoRA Adapters

Low-rank matrices (A and B) are injected into attention layers (query, key, value, output). Only these adapter weights are trained in FP16/BF16.

| Property | Value |
|---|---|
| Stage | `lora_adapters` |
| Role | `ingest` |
| Interface | `process(ctx) -> None` |
| Critical | yes |
| Source | `src/qlora_memory_lab/components/lora_adapters/` |
| Tests | `tests/unit/components/test_component_lora_adapters.py` |

## Behaviour

Validates, normalises, de-duplicates, and bounds the incoming candidate set.

## Contract

- Input is bounded by `max_input_candidates`.
- Output contains no duplicate ids.
- May introduce new candidate ids.
- Ordering is preserved or intentionally changed per role.

## On failure

Run fails; the request never reaches retrieval.

## Metrics

- `component_lora_adapters_runs_total`
- `component_lora_adapters_candidates_out` (histogram)
- `component_lora_adapters_removed_total`
