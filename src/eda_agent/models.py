"""Shared Pydantic types used across all eda_agent modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

AnalysisType = Literal[
    "describe",
    "groupby_compare",
    "correlation",
    "hypothesis_test",
    "feature_importance",
    "segment",
    "timeseries",
    "visualize",
]


# ---------------------------------------------------------------- profiler

class ColumnProfile(BaseModel):
    name: str
    dtype: str
    null_pct: float
    unique_count: int
    sample_values: list[Any]
    stats: dict[str, Any]  # shape depends on dtype
    flags: list[str] = Field(default_factory=list)
    # flags: ["likely_id", "high_null", "constant", "likely_target"]


class DatasetProfile(BaseModel):
    row_count: int
    column_count: int
    memory_mb: float
    duplicate_rows: int
    columns: list[ColumnProfile]
    correlations: dict[str, dict[str, float]] | None = None
    suspected_targets: list[str] = Field(default_factory=list)

    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def compact_view(self, max_samples: int = 3) -> str:
        """Compact text rendering used to ground every LLM call."""
        lines = [
            f"rows={self.row_count} cols={self.column_count} "
            f"mem={self.memory_mb:.1f}MB dup_rows={self.duplicate_rows}",
            f"suspected_targets={self.suspected_targets}",
            "columns:",
        ]
        for c in self.columns:
            samples = ", ".join(repr(v) for v in c.sample_values[:max_samples])
            stats = " ".join(f"{k}={v}" for k, v in list(c.stats.items())[:6])
            flags = f" flags={c.flags}" if c.flags else ""
            lines.append(
                f"  - {c.name} ({c.dtype}) null%={c.null_pct:.1f} "
                f"unique={c.unique_count} samples=[{samples}] {stats}{flags}"
            )
        if self.correlations:
            strong: list[str] = []
            seen: set[tuple[str, str]] = set()
            for a, row in self.correlations.items():
                for b, v in row.items():
                    key = tuple(sorted((a, b)))
                    if a != b and abs(v) >= 0.3 and key not in seen:
                        seen.add(key)
                        strong.append(f"{a}~{b}: {v:.2f}")
            if strong:
                lines.append("strong numeric correlations (|r|>=0.3):")
                lines.extend(f"  {s}" for s in sorted(strong)[:25])
        return "\n".join(lines)


# ---------------------------------------------------------------- planner

class Hypothesis(BaseModel):
    id: str
    question: str
    rationale: str
    analysis_type: AnalysisType
    target_columns: list[str]
    priority: float = Field(ge=0.0, le=1.0)
    status: Literal["pending", "running", "done", "dropped"] = "pending"
    parent_id: str | None = None


class Plan(BaseModel):
    goal: str
    hypotheses: list[Hypothesis] = Field(default_factory=list)

    def next_pending(self, priority_threshold: float = 0.0) -> Hypothesis | None:
        pending = [
            h for h in self.hypotheses
            if h.status == "pending" and h.priority > priority_threshold
        ]
        if not pending:
            return None
        return max(pending, key=lambda h: h.priority)

    def get(self, hypothesis_id: str) -> Hypothesis | None:
        return next((h for h in self.hypotheses if h.id == hypothesis_id), None)


# ---------------------------------------------------------------- codegen

class GeneratedCode(BaseModel):
    hypothesis_id: str
    source: str
    explanation: str = ""
    attempt: int = 1


# ---------------------------------------------------------------- sandbox

class ValidationResult(BaseModel):
    ok: bool
    errors: list[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    ok: bool
    stdout: str = ""
    stderr: str = ""
    result: Any | None = None
    chart_paths: list[str] = Field(default_factory=list)
    elapsed_ms: int = 0
    error: str | None = None
    error_type: str | None = None


# ---------------------------------------------------------------- interpreter

class Finding(BaseModel):
    hypothesis_id: str
    headline: str
    detail: str
    confidence: Literal["low", "med", "high"]
    supporting_numbers: list[str] = Field(default_factory=list)
    follow_ups: list[Hypothesis] = Field(default_factory=list)
    drops: list[str] = Field(default_factory=list)
    done: bool = False
    faithfulness_warnings: list[str] = Field(default_factory=list)
    chart_paths: list[str] = Field(default_factory=list)
    code: str = ""


# ---------------------------------------------------------------- reporter

class Report(BaseModel):
    goal: str
    executive_summary: str
    findings: list[Finding]
    steps_run: int
    elapsed_s: float
    total_tokens: int
    markdown_path: str | None = None
    html_path: str | None = None


# ---------------------------------------------------------------- config

class BudgetConfig(BaseModel):
    max_steps: int = 8
    max_wall_clock_s: int = 300
    max_total_tokens: int = 200_000


class SandboxConfig(BaseModel):
    cpu_seconds: int = 30
    memory_mb: int = 1024
    timeout_s: int = 60
    allow_imports: list[str] = Field(
        default_factory=lambda: [
            "pandas", "numpy", "scipy", "sklearn",
            "matplotlib", "seaborn", "statsmodels",
        ]
    )


class LLMConfig(BaseModel):
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 8192


class AgentConfig(BaseModel):
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    output_dir: str = "./runs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AgentConfig":
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls.model_validate(data)
