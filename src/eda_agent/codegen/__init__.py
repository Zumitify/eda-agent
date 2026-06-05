"""Codegen: Hypothesis -> Python analysis code (LLM call).

The generated code runs inside the sandbox driver, which pre-loads the
dataset as ``df`` and provides matplotlib in Agg mode. The contract baked
into the prompt:
- assign the answer to ``result`` (dict / DataFrame / scalar)
- optionally assign a matplotlib figure to ``fig`` (auto-saved to PNG)
- allowed imports only, no file/network I/O
- respect the dtypes reported in the profile
"""

from __future__ import annotations

import structlog
from pydantic import BaseModel

from eda_agent.llm import LLMClient
from eda_agent.models import DatasetProfile, Finding, GeneratedCode, Hypothesis

log = structlog.get_logger()

CODEGEN_SYSTEM = """\
You write short, correct Python analysis code for a sandboxed runner.

Environment contract (already set up — do NOT repeat it):
- `df` is a pandas DataFrame holding the full dataset, already loaded.
- `pd` (pandas), `np` (numpy), and `plt` (matplotlib.pyplot, Agg backend)
  are already imported. You may additionally import only: {allowed}.
- Assign your answer to a variable named `result` (a dict of named values,
  a small DataFrame, or a scalar). Keep `result` compact and self-explaining.
- If a chart helps, build it and assign the figure to `fig`
  (e.g. `fig, ax = plt.subplots()`); it is saved automatically.
- print() key intermediate numbers so they appear in stdout.

Hard rules:
- NO file I/O (no open/read_csv/to_csv), NO network, NO os/sys/subprocess.
- Use ONLY columns that exist in the profile below; match dtypes exactly
  as reported (no string ops on numeric columns, no .dt on non-datetime —
  convert with pd.to_datetime first if the profile shows object dates).
- Handle NaNs explicitly where they would change the answer.
- Keep it under ~40 lines. No functions/classes needed; straight-line code.
- Start each logical section with a brief `#` comment.

Respond with ONLY a Python code block (```python ... ```), nothing else.
"""

RETRY_SUFFIX = """

PREVIOUS ATTEMPT FAILED. Fix the error and return corrected code.
--- previous code ---
{code}
--- error ---
{error}
"""


class _CodeDraft(BaseModel):
    code: str
    explanation: str = ""


class CodeGenerator:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(
        self,
        hypothesis: Hypothesis,
        profile: DatasetProfile,
        prior_findings: list[Finding] | None = None,
        previous_code: str | None = None,
        previous_error: str | None = None,
        attempt: int = 1,
        allowed_imports: list[str] | None = None,
    ) -> GeneratedCode:
        allowed = ", ".join(
            allowed_imports
            or ["scipy", "sklearn", "statsmodels", "seaborn", "math", "json", "re"]
        )
        user = (
            f"HYPOTHESIS: {hypothesis.question}\n"
            f"ANALYSIS TYPE: {hypothesis.analysis_type}\n"
            f"TARGET COLUMNS: {hypothesis.target_columns}\n"
            f"RATIONALE: {hypothesis.rationale}\n\n"
            f"DATASET PROFILE:\n{profile.compact_view()}\n"
        )
        if prior_findings:
            context = "\n".join(
                f"- {f.headline}" for f in prior_findings[-5:]
            )
            user += f"\nFINDINGS SO FAR (avoid re-deriving these):\n{context}\n"
        if previous_error:
            user += RETRY_SUFFIX.format(code=previous_code or "", error=previous_error)

        text = self.llm.complete(
            system=CODEGEN_SYSTEM.format(allowed=allowed),
            user=user,
        )
        source = _extract_code_block(text)
        log.info(
            "codegen.generated",
            hypothesis=hypothesis.id, attempt=attempt, lines=source.count("\n") + 1,
        )
        return GeneratedCode(
            hypothesis_id=hypothesis.id,
            source=source,
            explanation=_extract_prose(text),
            attempt=attempt,
        )


def _extract_code_block(text: str) -> str:
    """Pull the first fenced code block; fall back to the whole reply."""
    if "```" not in text:
        return text.strip()
    parts = text.split("```")
    # parts[1] is the first fenced block's contents (possibly prefixed "python")
    block = parts[1]
    if block.lstrip().startswith(("python", "py")):
        block = block.lstrip().split("\n", 1)[1] if "\n" in block else ""
    return block.strip()


def _extract_prose(text: str) -> str:
    if "```" not in text:
        return ""
    return text.split("```")[0].strip()
