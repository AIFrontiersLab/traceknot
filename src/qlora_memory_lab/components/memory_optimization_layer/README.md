# Memory Optimization Layer

Implements gradient checkpointing (activations recomputed on backward pass) and double quantization (quantizing the quantization constants) to further reduce overhead.

| Property | Value |
|---|---|
| Stage name | `memory_optimization_layer` |
| Role | `enrich` |
| Interface | `process(ctx) -> None` |
| Critical | No. A failure degrades the run and downstream fallback restores a safe ordering. |
| Origin | architecture specification |

## Files

| File | Purpose |
|---|---|
| `config.py` | Frozen configuration dataclass and defaults |
| `service.py` | `MemoryOptimizationLayerService` (role strategy plus contract checks) and metric recording |
| `validators.py` | Pre/post conditions (bounded input, no duplicate or unknown ids, ordering) |
| `models.py` | Input snapshot and per-run report |
| `errors.py` | Component error types (all `StageError` subclasses) |
| `adapter.py` | Port protocol and the factory registered in the stage registry |

## Behaviour

Annotates candidates with structural features and collapses exact duplicates.

See also [`docs/components/memory_optimization_layer.md`](../../../../docs/components/memory_optimization_layer.md).
