"""Contract tests for the LoRA Adapters component (role: ingest)."""

import pytest

from qlora_memory_lab.components.lora_adapters import CONFIG, ROLE, build
from qlora_memory_lab.components.lora_adapters.errors import LoraAdaptersContractViolation
from qlora_memory_lab.components.lora_adapters.models import LoraAdaptersInput, LoraAdaptersReport
from qlora_memory_lab.components.lora_adapters.validators import validate_input, validate_output
from qlora_memory_lab.domain.models import Candidate, PipelineContext, Request


def _ctx(candidates, **request):
    req = Request.from_dict({"query": "evidence retrieval policy", **request})
    return PipelineContext(run_id="run_test", request=req, candidates=candidates)


def _cands():
    return [
        Candidate("d1", "evidence retrieval policy overview", prior_score=0.9, score=0.9, classification="public"),
        Candidate("d2", "unrelated cooking notes", prior_score=0.5, score=0.5, classification="internal"),
        Candidate("d3", "retrieval evidence and policy controls", prior_score=0.7, score=0.7, classification="internal"),
    ]


def test_role_and_name(services):
    stage = build(services)
    assert ROLE == "ingest"
    assert stage.name == CONFIG.name == "lora_adapters"
    assert stage.describe()["display_name"] == 'LoRA Adapters'


def test_process_records_report(services):
    stage = build(services)
    ctx = _ctx(_cands())
    stage.process(ctx)
    report = ctx.metadata["reports"]["lora_adapters"]
    assert report["stage"] == "lora_adapters"
    assert report["candidates_in"] == 3
    assert services.metrics.counter("component_lora_adapters_runs_total") == 1


def test_output_has_no_duplicate_ids(services):
    stage = build(services)
    ctx = _ctx(_cands())
    stage.process(ctx)
    ids = [c.doc_id for c in ctx.candidates]
    assert len(ids) == len(set(ids))


def test_input_bound_is_enforced():
    from dataclasses import replace

    ctx = _ctx(_cands())
    with pytest.raises(LoraAdaptersContractViolation):
        validate_input(ctx, replace(CONFIG, max_input_candidates=1))


def test_unknown_ids_rejected_unless_allowed():
    from dataclasses import replace

    ctx = _ctx(_cands())
    before = LoraAdaptersInput(query="q", candidate_ids=("d1",))
    strict = replace(CONFIG, may_introduce_ids=False, enforce_sorted_output=False)
    with pytest.raises(LoraAdaptersContractViolation):
        validate_output(ctx, before, strict)
    validate_output(ctx, before, replace(strict, may_introduce_ids=True))


def test_report_diff():
    report = LoraAdaptersReport.diff("lora_adapters", LoraAdaptersInput("q", ("a", "b")), ["b", "c"])
    assert report.added == ("c",)
    assert report.removed == ("a",)
    assert report.to_dict()["candidates_out"] == 2
