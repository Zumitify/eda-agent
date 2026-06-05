"""Orchestrator: the agent loop.

profile -> initial plan -> [pick -> codegen -> validate -> execute ->
interpret -> update plan]* -> report

Everything that can fail returns a structured error; the loop never
crashes mid-run. Worst case you get a report with whatever findings were
collected and a note that the budget ran out.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import structlog

from eda_agent.codegen import CodeGenerator
from eda_agent.interpreter import Interpreter
from eda_agent.llm import LLMClient
from eda_agent.models import (
    AgentConfig,
    DatasetProfile,
    ExecutionResult,
    Finding,
    GeneratedCode,
    Hypothesis,
    Plan,
    Report,
)
from eda_agent.planner import Planner
from eda_agent.profiler import profile_dataset
from eda_agent.reporter import Reporter
from eda_agent.sandbox import Executor, validate_code

log = structlog.get_logger()

MAX_RETRIES_PER_STEP = 2


class Agent:
    def __init__(self, config: AgentConfig, llm: LLMClient):
        self.config = config
        self.llm = llm
        self.planner = Planner(llm)
        self.codegen = CodeGenerator(llm)
        self.executor = Executor(config.sandbox)
        self.interpreter = Interpreter(llm)
        self.reporter = Reporter(llm)
        self._run_dir: Path | None = None
        self._trace_path: Path | None = None

    # ------------------------------------------------------------- run

    def run(self, dataset_path: str | Path, goal: str, sample_rows: int | None = None) -> Report:
        start = time.monotonic()
        dataset_path = Path(dataset_path)
        self._run_dir = self._make_run_dir()
        log.info("agent.start", dataset=str(dataset_path), goal=goal, run_dir=str(self._run_dir))

        # 1. profile (deterministic, once)
        profile = profile_dataset(dataset_path, sample_rows=sample_rows, goal=goal)
        self._save_json("profile.json", profile.model_dump())
        self._trace("profile", rows=profile.row_count, cols=profile.column_count)

        # 2. initial plan
        plan = self.planner.initial_plan(goal, profile)
        self._save_json("plan.json", plan.model_dump())
        self._trace("initial_plan", hypotheses=len(plan.hypotheses))
        for h in sorted(plan.hypotheses, key=lambda h: -h.priority):
            log.info("agent.hypothesis", id=h.id, priority=h.priority, q=h.question)

        findings: list[Finding] = []
        steps_run = 0

        if not plan.hypotheses:
            log.warning("agent.no_hypotheses", goal=goal)

        # 3-8. the loop
        for step_num in range(1, self.config.budget.max_steps + 1):
            if self._budget_exceeded(start):
                self._trace("stop", reason="budget")
                break
            hypothesis = plan.next_pending()
            if hypothesis is None:
                self._trace("stop", reason="no_pending_hypotheses")
                break

            hypothesis.status = "running"
            step_dir = self._run_dir / "steps" / f"{step_num:02d}_{hypothesis.id}"
            step_dir.mkdir(parents=True, exist_ok=True)
            log.info("agent.step", step=step_num, hypothesis=hypothesis.id, q=hypothesis.question)

            outcome = self._run_step(
                hypothesis, profile, findings, dataset_path, step_dir, sample_rows
            )
            steps_run += 1

            if outcome is None:
                hypothesis.status = "dropped"
                self._trace("step_failed", step=step_num, hypothesis=hypothesis.id)
                continue

            finding = self.interpreter.interpret(
                hypothesis, outcome[0], outcome[1], goal=goal
            )
            self._save_json(step_dir / "finding.json", finding.model_dump())
            findings.append(finding)
            plan = self.planner.update(plan, finding, profile)
            self._save_json("plan.json", plan.model_dump())
            self._trace(
                "finding", step=step_num, hypothesis=hypothesis.id,
                confidence=finding.confidence, headline=finding.headline,
            )
            log.info("agent.finding", headline=finding.headline, confidence=finding.confidence)

            if finding.done:
                self._trace("stop", reason="interpreter_done")
                break

        # 9. compose report
        elapsed = time.monotonic() - start
        report = self.reporter.compose(
            goal=goal,
            profile=profile,
            findings=findings,
            run_dir=self._run_dir,
            steps_run=steps_run,
            elapsed_s=elapsed,
            total_tokens=self.llm.total_tokens,
        )
        self._trace("report", markdown=report.markdown_path, html=report.html_path)
        log.info("agent.done", steps=steps_run, findings=len(findings), elapsed_s=round(elapsed, 1))
        return report

    # ------------------------------------------------------------- one step

    def _run_step(
        self,
        hypothesis: Hypothesis,
        profile: DatasetProfile,
        findings: list[Finding],
        dataset_path: Path,
        step_dir: Path,
        sample_rows: int | None,
    ) -> tuple[GeneratedCode, ExecutionResult] | None:
        """Codegen -> validate -> execute, retrying with error context.
        Returns None if all attempts failed."""
        previous_code: str | None = None
        previous_error: str | None = None

        for attempt in range(1, MAX_RETRIES_PER_STEP + 2):
            try:
                code = self.codegen.generate(
                    hypothesis, profile,
                    prior_findings=findings,
                    previous_code=previous_code,
                    previous_error=previous_error,
                    attempt=attempt,
                    allowed_imports=self.config.sandbox.allow_imports,
                )
            except Exception as e:
                log.error("agent.codegen_error", error=str(e))
                self._trace("codegen_error", hypothesis=hypothesis.id, error=str(e))
                return None

            (step_dir / f"code_attempt{attempt}.py").write_text(code.source)

            validation = validate_code(
                code.source,
                allow_imports=set(self.config.sandbox.allow_imports),
                known_columns=profile.column_names(),
            )
            if not validation.ok:
                previous_code = code.source
                previous_error = "static validation failed: " + "; ".join(validation.errors)
                self._trace(
                    "validation_failed", hypothesis=hypothesis.id,
                    attempt=attempt, errors=validation.errors,
                )
                continue

            exec_result = self.executor.execute(
                code.source, dataset_path,
                scratch_dir=step_dir / "scratch",
                sample_rows=sample_rows,
            )
            (step_dir / "stdout.txt").write_text(exec_result.stdout)
            if exec_result.stderr:
                (step_dir / "stderr.txt").write_text(exec_result.stderr)
            self._trace(
                "execute", hypothesis=hypothesis.id, attempt=attempt,
                ok=exec_result.ok, elapsed_ms=exec_result.elapsed_ms,
                error_type=exec_result.error_type,
            )

            if exec_result.ok:
                (step_dir / "code.py").write_text(code.source)
                self._save_json(
                    step_dir / "result.json",
                    {"result_repr": _safe_repr(exec_result.result),
                     "charts": exec_result.chart_paths},
                )
                return code, exec_result

            if exec_result.error_type == "Timeout":
                # retrying a timeout usually times out again — drop it
                return None
            previous_code = code.source
            previous_error = f"{exec_result.error_type}: {exec_result.error}\n{exec_result.stderr[-1500:]}"

        return None

    # ------------------------------------------------------------- plumbing

    def _budget_exceeded(self, start: float) -> bool:
        if time.monotonic() - start > self.config.budget.max_wall_clock_s:
            log.warning("agent.budget", which="wall_clock")
            return True
        if self.llm.total_tokens > self.config.budget.max_total_tokens:
            log.warning("agent.budget", which="tokens", used=self.llm.total_tokens)
            return True
        return False

    def _make_run_dir(self) -> Path:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = Path(self.config.output_dir) / stamp
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _save_json(self, rel_path: str | Path, data) -> None:
        path = self._run_dir / rel_path if not Path(rel_path).is_absolute() else Path(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str))

    def _trace(self, event: str, **fields) -> None:
        if self._trace_path is None:
            self._trace_path = self._run_dir / "trace.jsonl"
        record = {"ts": datetime.now().isoformat(), "event": event, **fields}
        with open(self._trace_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")


def _safe_repr(value, limit: int = 5000) -> str:
    try:
        r = repr(value)
    except Exception:
        return "<unrepresentable>"
    return r[:limit]
