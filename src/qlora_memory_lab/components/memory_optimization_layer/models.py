"""Value objects describing what Memory Optimization Layer did during one run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class MemoryOptimizationLayerInput:
    query: str
    candidate_ids: tuple[str, ...]

    @classmethod
    def from_context(cls, ctx) -> "MemoryOptimizationLayerInput":
        return cls(query=ctx.request.query, candidate_ids=tuple(c.doc_id for c in ctx.candidates))


@dataclass(frozen=True)
class MemoryOptimizationLayerReport:
    stage: str
    candidates_in: int
    candidates_out: int
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    notes: dict = field(default_factory=dict)

    @classmethod
    def diff(cls, stage: str, before: MemoryOptimizationLayerInput, after_ids: list[str], **notes) -> "MemoryOptimizationLayerReport":
        prior, now = set(before.candidate_ids), set(after_ids)
        return cls(
            stage=stage,
            candidates_in=len(before.candidate_ids),
            candidates_out=len(after_ids),
            added=tuple(sorted(now - prior)),
            removed=tuple(sorted(prior - now)),
            notes=dict(notes),
        )

    def to_dict(self) -> dict:
        out = asdict(self)
        out["added"] = list(self.added)
        out["removed"] = list(self.removed)
        return out
