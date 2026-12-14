# Data flow

1. Load Base Model: Initialize LLM with `load_in_4bit=True` and `bnb_4bit_quant_type='nf4'`.
2. Inject Adapters: Apply `LoraConfig` to target modules (e.g., `q_proj`, `v_proj`).
3. Configure Optimizer: Use `paged_adamw_32bit` to handle optimizer states in CPU memory if VRAM is tight.
4. Train: Execute training loop with gradient accumulation and checkpointing.
5. Merge & Export: Merge LoRA weights into the base model for inference (optional) or save adapters separately.
6. Benchmark: Compare VRAM usage and task performance against baseline LoRA (16-bit) and Full Fine-Tuning.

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

The `PipelineContext` is the only mutable object in a run. Stages read the request,
mutate candidates, and append decisions. Nothing else carries run state.
