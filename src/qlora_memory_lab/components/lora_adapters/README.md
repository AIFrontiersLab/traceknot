# LoRA Adapters

Low-rank matrices (A and B) are injected into attention layers (query, key, value, output). Only these adapter weights are trained in FP16/BF16.

| Property | Value |
|---|---|
| Stage name | `lora_adapters` |
| Role | `ingest` |
| Interface | `process(ctx) -> None` |
| Critical | Yes. A failure stops the run. |
| Origin | architecture specification |

## Files

| File | Purpose |
|---|---|
| `config.py` | Frozen configuration dataclass and defaults |
| `service.py` | `LoraAdaptersService` (role strategy plus contract checks) and metric recording |
| `validators.py` | Pre/post conditions (bounded input, no duplicate or unknown ids, ordering) |
| `models.py` | Input snapshot and per-run report |
| `errors.py` | Component error types (all `StageError` subclasses) |
| `adapter.py` | Port protocol and the factory registered in the stage registry |

## Behaviour

Validates, normalises, de-duplicates, and bounds the incoming candidate set.

See also [`docs/components/lora_adapters.md`](../../../../docs/components/lora_adapters.md).
