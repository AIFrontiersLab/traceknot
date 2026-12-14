# Memory Optimization Layer

Implements gradient checkpointing (activations recomputed on backward pass) and double quantization (quantizing the quantization constants) to further reduce overhead.

| Property | Value |
|---|---|
| Stage | `memory_optimization_layer` |
| Role | `enrich` |
| Interface | `process(ctx) -> None` |
| Critical | no |
| Source | `src/qlora_memory_lab/components/memory_optimization_layer/` |
| Tests | `tests/unit/components/test_component_memory_optimization_layer.py` |

## Behaviour

Annotates candidates with structural features and collapses exact duplicates.

## Contract

- Input is bounded by `max_input_candidates`.
- Output contains no duplicate ids.
- Never introduces candidate ids that were not in its input.
- Ordering is preserved or intentionally changed per role.

## On failure

Run degrades; candidates continue without annotations.

## Metrics

- `component_memory_optimization_layer_runs_total`
- `component_memory_optimization_layer_candidates_out` (histogram)
- `component_memory_optimization_layer_removed_total`
