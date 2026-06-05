"""Interpreter: execution result -> structured Finding (LLM call) with a
post-hoc faithfulness check.

Faithfulness check: every entry in ``supporting_numbers`` must appear in
the stdout or the stringified result. Numbers that don't are flagged, the
finding is downgraded to confidence=low, and a warning is recorded.
"""

from __future__ import annotations

import re
from typing import Any

import structlog

from eda_agent.llm import LLMClient
from eda_agent.models import ExecutionResult, Finding, GeneratedCode, Hypothesis

log = structlog.get_logger()

INTERPRET_SYSTEM = """\
You are an expert data analyst interpreting the output of one analysis step.

Given the hypothesis, the code that ran, and its output, produce a Finding:
- headline: ONE sentence, the punchline, with the key number in it.
- detail: 2-4 sentences citing the evidence. NO claims beyond the output.
- confidence: high (clear signal), med (suggestive), low (weak/ambiguous).
- supporting_numbers: the exact numeric values you relied on, copied
  VERBATIM from the stdout/result (same digits, e.g. "0.2367", "42.5%").
- follow_ups: 0-2 NEW hypotheses worth testing next (only if genuinely
  informative; analysis_type from the allowed enum; target_columns must
  exist in the dataset).
- drops: ids of pending hypotheses this output has made uninteresting.
- done: true ONLY if the goal is now fully answered and more steps would
  add nothing.

Never invent numbers. If the output is empty or an error, say so plainly
with confidence=low.
"""

STDOUT_LIMIT = 2000
RESULT_LIMIT = 2000


class Interpreter:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def interpret(
        self,
        hypothesis: Hypothesis,
        code: GeneratedCode,
        exec_result: ExecutionResult,
        goal: str = "",
    ) -> Finding:
        result_str = summarize_result(exec_result.result)
        chart_note = (
            f"{len(exec_result.chart_paths)} chart(s) were plotted by the code above."
            if exec_result.chart_paths else "No charts."
        )
        finding = self.llm.complete_structured(
            system=INTERPRET_SYSTEM,
            user=(
                f"GOAL: {goal}\n"
                f"HYPOTHESIS ({hypothesis.id}): {hypothesis.question}\n\n"
                f"CODE THAT RAN:\n```python\n{code.source}\n```\n\n"
                f"STDOUT (truncated):\n{exec_result.stdout[:STDOUT_LIMIT]}\n\n"
                f"RESULT VALUE:\n{result_str[:RESULT_LIMIT]}\n\n"
                f"CHARTS: {chart_note}"
            ),
            output_model=Finding,
        )
        # Force linkage regardless of what the LLM echoed back.
        finding.hypothesis_id = hypothesis.id
        finding.chart_paths = list(exec_result.chart_paths)
        finding.code = code.source

        finding = check_faithfulness(
            finding, exec_result.stdout, result_str
        )
        log.info(
            "interpreter.finding",
            hypothesis=hypothesis.id,
            confidence=finding.confidence,
            warnings=len(finding.faithfulness_warnings),
        )
        return finding


# ---------------------------------------------------------------- helpers

def summarize_result(result: Any) -> str:
    """Render the sandbox `result` value for the LLM: DataFrame head +
    describe, dict pretty-printed, scalar as-is."""
    if result is None:
        return "(no result value)"
    try:
        import pandas as pd

        if isinstance(result, pd.DataFrame):
            head = result.head(10).to_string()
            desc = ""
            num = result.select_dtypes("number")
            if not num.empty:
                desc = "\n\ndescribe():\n" + num.describe().to_string()
            return f"DataFrame {result.shape}:\n{head}{desc}"
        if isinstance(result, pd.Series):
            return f"Series len={len(result)}:\n{result.head(15).to_string()}"
    except ImportError:
        pass
    if isinstance(result, dict):
        return "\n".join(f"{k}: {v}" for k, v in result.items())
    return str(result)


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers_in(text: str) -> set[str]:
    """All numeric tokens in `text`, plus rounded variants so '0.2367'
    in the source matches a claim of '0.24'."""
    found: set[str] = set()
    for m in _NUMBER_RE.finditer(text):
        tok = m.group()
        found.add(tok)
        if "." in tok:
            try:
                f = float(tok)
                for nd in (0, 1, 2, 3):
                    found.add(f"{round(f, nd):g}")
                    found.add(f"{round(f, nd):.{nd}f}" if nd else str(int(round(f))))
            except ValueError:
                pass
    return found


def check_faithfulness(finding: Finding, stdout: str, result_str: str) -> Finding:
    """Verify every supporting number appears in the actual output.
    Unverifiable numbers downgrade confidence to low."""
    source_numbers = _numbers_in(stdout) | _numbers_in(result_str)
    warnings: list[str] = []
    for claim in finding.supporting_numbers:
        claimed = _NUMBER_RE.findall(claim)
        if not claimed:
            continue  # non-numeric claim string; nothing to verify
        missing = [c for c in claimed if c not in source_numbers]
        if missing:
            warnings.append(
                f"claimed number(s) {missing} not found in analysis output"
            )
    if warnings:
        finding.faithfulness_warnings = warnings
        if finding.confidence != "low":
            log.warning(
                "interpreter.faithfulness_downgrade",
                from_confidence=finding.confidence, warnings=warnings,
            )
            finding.confidence = "low"
    return finding
