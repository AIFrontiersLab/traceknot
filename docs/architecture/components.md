# Components (C4 level 3)

| # | Stage | Role | Critical | Source |
|---|---|---|---|---|
| 1 | `lora_adapters` (LoRA Adapters) | `ingest` | yes | [component](../components/lora_adapters.md) |
| 2 | `corpus_retrieval` (Corpus Retrieval) | `retrieve` | no | built-in |
| 3 | `memory_optimization_layer` (Memory Optimization Layer) | `enrich` | no | [component](../components/memory_optimization_layer.md) |
| 4 | `ranking_cache` (Ranking Cache) | `cache` | no | [component](../components/ranking_cache.md) |
| 5 | `quantized_base_model` (Quantized Base Model) | `score` | no | [component](../components/quantized_base_model.md) |
| 6 | `evaluation_calibration_module` (Evaluation & Calibration Module) | `score` | no | [component](../components/evaluation_calibration_module.md) |
| 7 | `graceful_fallback` (Graceful Fallback) | `fallback` | no | built-in |
| 8 | `access_policy` (Access Policy) | `policy` | yes | built-in |
| 9 | `token_budget_governor` (Token Budget Governor) | `budget` | no | [component](../components/token_budget_governor.md) |
| 10 | `answer_assembly` (Answer Assembly) | `answer` | yes | built-in |

Each concept component follows the same internal layout so reviewers can navigate
any of them blind: `config.py`, `port.py`, `service.py`, `validators.py`, `models.py`,
`metrics.py`, `errors.py`, `adapter.py`.
