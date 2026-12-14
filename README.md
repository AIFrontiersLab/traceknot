# QLoRA Memory Lab

Implement Quantized Low-Rank Adaptation (QLoRA). This architecture combines 4-bit NormalFloat (NF4) quantization of the base model weights with Low-Rank Adaptation (LoRA) for training. This allows fine-tuning of 65B+ parameter models on a single 48GB GPU, or even 24GB GPUs with gradient checkpointing.

[![CI](https://img.shields.io/badge/ci-pytest-blue)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/runtime%20deps-zero-brightgreen)
![Architecture](https://img.shields.io/badge/architecture-hexagonal-purple)

This repository implements **QLoRA Memory Lab** as **Hexagonal pipeline with pluggable stages**. The concept path centres on **Quantized Base Model**, **LoRA Adapters**, **Memory Optimization Layer**, and **Evaluation & Calibration Module**. In this design, scoring and ordering stay behind swappable ports, candidates can be annotated without coupling to infrastructure, and inbound requests are validated and bounded at the edge. The runtime uses only the Python standard library, so every behaviour in this README can be run and tested on a laptop in seconds.

## Contents

- [Why this exists](#why-this-exists)
- [Architecture at a glance](#architecture-at-a-glance)
- [Pipeline stages](#pipeline-stages)
- [Components](#components)
- [Quick start](#quick-start)
- [HTTP API](#http-api)
- [Configuration](#configuration)
- [Governance model](#governance-model)
- [Resilience model](#resilience-model)
- [Observability](#observability)
- [Design trade-offs](#design-trade-offs)
- [Failure modes](#failure-modes)
- [Project layout](#project-layout)
- [Testing strategy](#testing-strategy)
- [Extending the pipeline](#extending-the-pipeline)
- [Deployment](#deployment)
- [Design integrity](#design-integrity)
- [Limitations](#limitations)

## Why this exists

Fine-tuning large language models (LLMs) typically requires prohibitive amounts of GPU memory (VRAM), often exceeding the capacity of single consumer-grade GPUs. The engineering challenge is to enable high-quality fine-tuning in resource-constrained environments by minimizing memory footprint without significant degradation in model performance.

QLoRA democratizes LLM fine-tuning by reducing memory requirements by up to 3x compared to standard LoRA, enabling high-quality adaptation on single consumer GPUs. The key engineering insight is that the base model weights can be safely quantized to 4-bit without significant performance loss, provided that the adapters are trained in higher precision and gradient checkpointing is utilized.

Most write-ups of Hexagonal pipeline with pluggable stages stop at a box diagram. This repository goes further: every box is a module, every arrow is a port, and every failure mode named in the design has a test that injects it.

## Architecture at a glance

**QLoRA Memory Lab** follows **Hexagonal pipeline with pluggable stages**.

Concept components and how they collaborate:

- **Quantized Base Model** (`score`): The pre-trained LLM weights are loaded in 4-bit NormalFloat (NF4) precision. This reduces memory footprint by ~75% compared to FP16/BF16. These weights are frozen during training.

- **LoRA Adapters** (`ingest`): Low-rank matrices (A and B) are injected into attention layers (query, key, value, output). Only these adapter weights are trained in FP16/BF16.

- **Memory Optimization Layer** (`enrich`): Implements gradient checkpointing (activations recomputed on backward pass) and double quantization (quantizing the quantization constants) to further reduce overhead.

- **Evaluation & Calibration Module** (`score`): A pipeline to evaluate the fine-tuned model on a hold-out set. Includes tools to measure the 'quantization gap' (performance difference between FP16 and QLoRA).

The service is hexagonal: inbound adapters (HTTP, CLI) drive an application bus; domain rules and stage strategies sit inside; outbound adapters implement ports for persistence, corpus access, caching, events, and audit. Only `container.py` wires concrete classes.

```mermaid
flowchart TB
    subgraph Inbound[Inbound adapters]
        http[WSGI HTTP API]
        cli[CLI]
    end
    subgraph Application
        bus[Message bus] --> handlers[Use-case handlers]
        handlers --> orch[Orchestrator]
        handlers --> uow[Unit of work]
    end
    subgraph Core[Domain + stages]
        stages[Stage strategies] --> domain[Domain model and rules]
        components[Concept components] --> stages
    end
    subgraph CrossCutting[Cross-cutting]
        res[Resilience]
        gov[Governance]
        obs[Observability]
        wf[Workflows]
    end
    subgraph Outbound[Outbound adapters]
        repo[Run repositories]
        corpus[Corpus]
        cache[TTL cache]
        events[Event bus]
        audit[Audit sinks]
    end
    http --> bus
    cli --> bus
    orch --> stages
    orch --> res
    orch --> obs
    orch --> wf
    stages --> gov
    stages -. ports .-> Outbound
    uow -. ports .-> repo
```

### Request flow

```mermaid
flowchart LR
    client([Client]) --> api[HTTP / CLI adapter]
    api --> bus[[Message bus]]
    bus --> orch{{Orchestrator}}
    orch --> s0["LoRA Adapters<br/><i>ingest</i>"]
    s0 --> s1["Corpus Retrieval<br/><i>retrieve</i>"]
    s1 --> s2["Memory Optimization Layer<br/><i>enrich</i>"]
    s2 --> s3["Ranking Cache<br/><i>cache</i>"]
    s3 --> s4["Quantized Base Model<br/><i>score</i>"]
    s4 --> s5["Evaluation & Calibration Module<br/><i>score</i>"]
    s5 --> s6["Graceful Fallback<br/><i>fallback</i>"]
    s6 --> s7["Access Policy<br/><i>policy</i>"]
    s7 --> s8["Token Budget Governor<br/><i>budget</i>"]
    s8 --> s9["Answer Assembly<br/><i>answer</i>"]
    s9 --> out([Outcome: answer or abstain])
    orch -.-> obs[(Metrics / traces / audit)]
    orch -.-> store[(Run repository)]
```

### Data flow

1. Load Base Model: Initialize LLM with `load_in_4bit=True` and `bnb_4bit_quant_type='nf4'`.
2. Inject Adapters: Apply `LoraConfig` to target modules (e.g., `q_proj`, `v_proj`).
3. Configure Optimizer: Use `paged_adamw_32bit` to handle optimizer states in CPU memory if VRAM is tight.
4. Train: Execute training loop with gradient accumulation and checkpointing.
5. Merge & Export: Merge LoRA weights into the base model for inference (optional) or save adapters separately.
6. Benchmark: Compare VRAM usage and task performance against baseline LoRA (16-bit) and Full Fine-Tuning.

## Pipeline stages

For **QLoRA Memory Lab**, the default stage order is `lora_adapters`, `corpus_retrieval`, `memory_optimization_layer`, `ranking_cache`, `quantized_base_model`, `evaluation_calibration_module`, `graceful_fallback`, `access_policy`, `token_budget_governor`, and `answer_assembly`. Stages are ordered by role so ingest comes first, policy and budget gates sit before release, and answer assembly is last. Override the topology with `pipeline.stages` in any profile or `QLORA_MEMORY_LAB_PIPELINE__STAGES`.

| # | Stage | Role | Critical | Source |
|---|---|---|---|---|
| 1 | `lora_adapters` (LoRA Adapters) | `ingest` | yes | [component](docs/components/lora_adapters.md) |
| 2 | `corpus_retrieval` (Corpus Retrieval) | `retrieve` | no | built-in |
| 3 | `memory_optimization_layer` (Memory Optimization Layer) | `enrich` | no | [component](docs/components/memory_optimization_layer.md) |
| 4 | `ranking_cache` (Ranking Cache) | `cache` | no | [component](docs/components/ranking_cache.md) |
| 5 | `quantized_base_model` (Quantized Base Model) | `score` | no | [component](docs/components/quantized_base_model.md) |
| 6 | `evaluation_calibration_module` (Evaluation & Calibration Module) | `score` | no | [component](docs/components/evaluation_calibration_module.md) |
| 7 | `graceful_fallback` (Graceful Fallback) | `fallback` | no | built-in |
| 8 | `access_policy` (Access Policy) | `policy` | yes | built-in |
| 9 | `token_budget_governor` (Token Budget Governor) | `budget` | no | [component](docs/components/token_budget_governor.md) |
| 10 | `answer_assembly` (Answer Assembly) | `answer` | yes | built-in |

## Components

| Component | Role | Responsibility |
|---|---|---|
| [Quantized Base Model](docs/components/quantized_base_model.md) | `score` | The pre-trained LLM weights are loaded in 4-bit NormalFloat (NF4) precision. This reduces memory footprint by ~75% compared to FP16/BF16. These weights are frozen during training. |
| [LoRA Adapters](docs/components/lora_adapters.md) | `ingest` | Low-rank matrices (A and B) are injected into attention layers (query, key, value, output). Only these adapter weights are trained in FP16/BF16. |
| [Memory Optimization Layer](docs/components/memory_optimization_layer.md) | `enrich` | Implements gradient checkpointing (activations recomputed on backward pass) and double quantization (quantizing the quantization constants) to further reduce overhead. |
| [Evaluation & Calibration Module](docs/components/evaluation_calibration_module.md) | `score` | A pipeline to evaluate the fine-tuned model on a hold-out set. Includes tools to measure the 'quantization gap' (performance difference between FP16 and QLoRA). |
| [Ranking Cache](docs/components/ranking_cache.md) | `cache` | Short-circuits repeated identical requests with a TTL-bounded ranking cache keyed by principal. |
| [Token Budget Governor](docs/components/token_budget_governor.md) | `budget` | Enforces per-request and global token ceilings before evidence reaches the answer stage. |

Concept modules for **QLoRA Memory Lab** live under `src/qlora_memory_lab/components/` (`quantized_base_model/`, `lora_adapters/`, `memory_optimization_layer/`, and `evaluation_calibration_module/`). Each folder owns its config, port, service, validators, models, metrics, errors, and registry adapter.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test
python -m qlora_memory_lab describe
python -m qlora_memory_lab run examples/requests/governed_query.json
python -m qlora_memory_lab serve --port 8080
```

Library use for **QLoRA Memory Lab**:

```python
from qlora_memory_lab import build_container
from qlora_memory_lab.application.commands import RunPipeline

container = build_container()
outcome = container.bus.handle(RunPipeline(request={
    "query": 'How does QLoRA Memory Lab address: Measure fine-tuning quality and memory trade-offs?',
    "principal": {"subject": "alice", "roles": ["reader"], "groups": ["eng"]},
    "candidates": [{"doc_id": "a", "text": 'Measure fine-tuning quality and memory trade-offs.', "score": 0.8}],
}))
print(outcome["status"], outcome.get("answer"))
```

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | Liveness for **QLoRA Memory Lab** |
| GET | `/readyz` | Readiness (stages loaded, breakers closed, hooks healthy) |
| GET | `/metrics` | Prometheus exposition for this service |
| GET | `/v1/pipeline` | Stage topology for `qlora_memory_lab` |
| POST | `/v1/runs` | Execute a run of this pipeline |
| GET | `/v1/runs` | Recent run summaries |
| GET | `/v1/runs/{run_id}` | Full run record including checkpoints |

A run returns HTTP `200` when completed or abstained. Errors share one envelope: `{"error": {"code", "message", "details"}, "request_id"}`. Full reference: [docs/api/http.md](docs/api/http.md) and [docs/api/openapi.yaml](docs/api/openapi.yaml).

## Configuration

Configuration for **QLoRA Memory Lab** follows precedence: code defaults < TOML profile (`--config` or `QLORA_MEMORY_LAB_CONFIG`) < environment (`QLORA_MEMORY_LAB_<SECTION>__<KEY>`). Unknown keys are rejected at startup.

Knobs that matter most for this design: `QLORA_MEMORY_LAB_PIPELINE__TOP_K`, `QLORA_MEMORY_LAB_CACHE__ENABLED`, `QLORA_MEMORY_LAB_BUDGET__DEFAULT_TOKENS`, and `QLORA_MEMORY_LAB_GOVERNANCE__REDACT_PII`.

```bash
QLORA_MEMORY_LAB_PIPELINE__TOP_K=5 QLORA_MEMORY_LAB_CACHE__ENABLED=false python -m qlora_memory_lab config
```

Profiles: [`config/default.toml`](config/default.toml), `development.toml`, `production.toml`, `test.toml`. Reference: [docs/api/configuration.md](docs/api/configuration.md).

## Governance model

Governance for **QLoRA Memory Lab** is enforced by the stages in this pipeline (`budget` and `policy`).

- **Operation authorization:** callers need `run:create` before they can drive **QLoRA Memory Lab**.
- **Fail-closed access policy:** tenant, clearance, and ACL checks deny by default; if the policy stage fails, no candidate survives.
- **PII redaction:** e-mail, phone, SSN, and card numbers are redacted before text reaches answer assembly in **QLoRA Memory Lab**.
- **Budgets:** per-request token budgets are bounded by a hard ceiling before evidence is released.
- **Evidence-backed release:** answer assembly abstains when surviving evidence is insufficient for **QLoRA Memory Lab**.

Details: [docs/architecture/governance.md](docs/architecture/governance.md), [docs/architecture/security.md](docs/architecture/security.md).

## Resilience model

**QLoRA Memory Lab** treats `lora_adapters`, `access_policy`, and `answer_assembly` as critical (failure stops or fails closed). Non-critical stages such as `corpus_retrieval`, `memory_optimization_layer`, `ranking_cache`, `quantized_base_model`, and `evaluation_calibration_module` degrade and continue when possible.

| Mechanism | Scope | Behaviour for this service |
|---|---|---|
| Circuit breaker | per stage | closed → open after N failures → half-open after reset |
| Retry | per stage call | exponential backoff, retryable errors only |
| Deadline | per stage | overruns are flagged in events and metrics |
| Bulkhead | per process | rejects work beyond the in-flight limit |
| Rate limiter | per tenant | token bucket on mutating HTTP calls |
| Fallback | pipeline | restores prior-score order when a non-critical stage degrades |

```mermaid
stateDiagram-v2
    [*] --> closed
    closed --> open: failures >= threshold
    open --> half_open: reset timeout elapsed
    half_open --> closed: probe succeeds
    half_open --> open: probe fails
```

Details: [docs/architecture/resilience.md](docs/architecture/resilience.md).

## Observability

Observability is first-class for **QLoRA Memory Lab**:

- Structured JSON logs with run and request ids.
- In-process tracing with nested spans (`run` → `stage:<name>`).
- Prometheus metrics: `pipeline_runs_total`, `stage_executions_total`, `stage_duration_ms`, plus `component_quantized_base_model_runs_total`, `component_lora_adapters_runs_total`, `component_memory_optimization_layer_runs_total`, and `component_evaluation_calibration_module_runs_total`.
- Per-stage checkpoints stored with every run record.
- Domain events on an internal bus (`run.started`, `run.completed`, `run.abstained`, `run.failed`, `stage.degraded`, and `candidate.denied`).

## Design trade-offs

See [docs/trade-offs.md](docs/trade-offs.md).

The structural decisions are recorded as ADRs in [docs/adr/](docs/adr/).

## Failure modes


Per-stage behaviour in this repository:
| Stage | Role | On failure |
|---|---|---|
| `lora_adapters` (LoRA Adapters) | `ingest` | Run fails; the request never reaches retrieval. |
| `corpus_retrieval` (Corpus Retrieval) | `retrieve` | Run degrades; supplied candidates (if any) continue. |
| `memory_optimization_layer` (Memory Optimization Layer) | `enrich` | Run degrades; candidates continue without annotations. |
| `ranking_cache` (Ranking Cache) | `cache` | Run degrades; the request is treated as a cache miss. |
| `quantized_base_model` (Quantized Base Model) | `score` | Run degrades; fallback restores upstream prior order. |
| `evaluation_calibration_module` (Evaluation & Calibration Module) | `score` | Run degrades; fallback restores upstream prior order. |
| `graceful_fallback` (Graceful Fallback) | `fallback` | Run degrades; ordering from the last healthy stage is kept. |
| `access_policy` (Access Policy) | `policy` | Run fails closed: no candidates survive, the run abstains with `policy_unavailable`. |
| `token_budget_governor` (Token Budget Governor) | `budget` | Run degrades; the answer stage still applies `top_k`. |
| `answer_assembly` (Answer Assembly) | `answer` | Run fails with `stage_failure:<name>`. |

These behaviours are listed in [docs/failure-modes.md](docs/failure-modes.md) and exercised in `tests/integration/test_degradation.py`.

## Project layout

```text
src/qlora_memory_lab/
├── kernel/          # Result, errors, ids, clock, specification helpers
├── config/          # typed settings, TOML + env loader
├── domain/          # entities, policies, and invariants for QLoRA Memory Lab
├── ports/           # protocols the core needs
├── stages/          # role strategies used by this pipeline
├── components/      # concept components for QLoRA Memory Lab
│   ├── quantized_base_model/     # Quantized Base Model (score)
│   ├── lora_adapters/     # LoRA Adapters (ingest)
│   ├── memory_optimization_layer/     # Memory Optimization Layer (enrich)
│   ├── evaluation_calibration_module/     # Evaluation & Calibration Module (score)
├── application/     # orchestrator, handlers, bus, unit of work
├── resilience/      # breaker, retry, deadline, bulkhead, rate limiter
├── governance/      # policy engine, budgets, RBAC, redaction
├── observability/   # logging, tracing, metrics, audit, health
├── workflows/       # run state machine and checkpoints
├── plugins/         # stage registry and lifecycle hooks
├── adapters/        # HTTP, CLI, and outbound adapters
├── container.py     # composition root
└── stage_catalog.py # default topology for qlora-memory-lab
tests/               # unit, integration, contract, property, e2e
docs/                # architecture, ADRs, components, runbooks, API
deploy/              # Kubernetes manifests and Helm chart
examples/            # sample requests and corpus for QLoRA Memory Lab
benchmarks/          # throughput and latency harness
```

## Testing strategy

| Layer | Location | What it proves for **QLoRA Memory Lab** |
|---|---|---|
| Unit | `tests/unit/` | each module in isolation with fake clocks and in-memory adapters |
| Component | `tests/unit/components/` | `test_component_quantized_base_model.py`, `test_component_lora_adapters.py`, `test_component_memory_optimization_layer.py`, and `test_component_evaluation_calibration_module.py` honour their contracts |
| Contract | `tests/contract/` | adapters satisfy ports; every registered stage honours the stage contract |
| Integration | `tests/integration/` | orchestrator, HTTP, CLI, budget exhaustion, degradation, and breaker behaviour |
| Property | `tests/property/` | seeded randomized requests never violate ordering or access invariants |
| Scenario | `tests/e2e/` | data-driven scenarios in `tests/fixtures/scenarios.json` |

```bash
make test
make test-fast
make bench
```

## Extending the pipeline

Register a new stage for **QLoRA Memory Lab** without touching the orchestrator:

```python
from qlora_memory_lab.plugins.registry import StageRegistry
from qlora_memory_lab.stage_catalog import register_all
from qlora_memory_lab.stages.base import Stage

class QloraSignal(Stage):
    role = 'score'
    def process(self, ctx):
        # project-specific enrichment for QLoRA Memory Lab
        for c in ctx.candidates:
            c.score += 0.01
        ctx.candidates.sort(key=lambda c: -c.score)

registry = StageRegistry()
register_all(registry)
registry.register('qlora_signal', 'score', lambda s: QloraSignal('qlora_signal', s), source="plugin")
```

Then add `'qlora_signal'` to `pipeline.stages`. See
[docs/guides/extending-stages.md](docs/guides/extending-stages.md) and
[examples/custom_stage_plugin.py](examples/custom_stage_plugin.py).

## Deployment

- Container image: [`Dockerfile`](Dockerfile) (non-root, health-checked) for `qlora_memory_lab`.
- Local stack: [`docker-compose.yml`](docker-compose.yml).
- Kubernetes: [`deploy/k8s/`](deploy/k8s/) (Deployment, Service, HPA, PDB, NetworkPolicy, ConfigMap).
- Helm: [`deploy/helm/qlora-memory-lab/`](deploy/helm/qlora-memory-lab/).

```mermaid
flowchart LR
    lb[Ingress / load balancer] --> svc[Service]
    svc --> p1[qlora-memory-lab pod 1]
    svc --> p2[qlora-memory-lab pod 2]
    svc --> p3[qlora-memory-lab pod N]
    hpa[HorizontalPodAutoscaler] -. scales .-> p1
    cm[(ConfigMap: TOML profile)] -.-> p1
    prom[(Prometheus)] -. scrapes /metrics .-> svc
    pvc[(Volume: jsonl runs + audit)] -.-> p1
```

## Design integrity

Design decisions for **QLoRA Memory Lab** are recorded as ADRs under [docs/adr/](docs/adr/). The executable test suite in this repository is the authoritative check of runtime behaviour.

## Limitations

- The reference scorer is lexical (BM25-style). Production deployments should register a learned relevance model behind the same `RelevanceScorer` port.
- Persistence is in-memory or JSON Lines. Use a transactional store behind `RunRepository` for multi-replica deployments of **QLoRA Memory Lab**.
- The event bus and tracer are in-process. Bridge them to your platform's messaging and tracing systems via the provided ports.
- Budget accounting in the reference build is token-oriented; map monetary or tool-call ceilings onto the same budget port for production limits.

## License

MIT. See [LICENSE](LICENSE).
