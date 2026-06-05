"""Reporter: compose the final narrative report.

1. Executive summary — one constrained LLM call (no claims beyond findings).
2. Findings section — Jinja-rendered, one block per finding with code,
   charts, supporting numbers.
3. Appendix — profile summary, steps, time, token cost.

Outputs report.md and report.html (markdown-it-py + embedded CSS); charts
are copied into a sibling charts/ directory and referenced relatively.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import structlog
from jinja2 import Environment, FileSystemLoader, select_autoescape

from eda_agent.llm import LLMClient
from eda_agent.models import DatasetProfile, Finding, Report

log = structlog.get_logger()

SUMMARY_SYSTEM = """\
You write the executive summary of a data-analysis report.

Rules:
- 4-6 sentences, plain prose, no bullet points, no headers.
- Every claim MUST come from a finding's headline or detail below. Do not
  add numbers, causes, or recommendations that are not in the findings.
- Lead with the most decisive finding relative to the goal.
- If the findings are weak or empty, say so honestly.
"""

CONFIDENCE_ORDER = {"high": 0, "med": 1, "low": 2}


class Reporter:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        templates_dir = Path(__file__).parent / "templates"
        self.env = Environment(
            loader=FileSystemLoader(templates_dir),
            autoescape=select_autoescape(disabled_extensions=("md",), default=False),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def compose(
        self,
        goal: str,
        profile: DatasetProfile,
        findings: list[Finding],
        run_dir: Path,
        steps_run: int,
        elapsed_s: float,
        total_tokens: int,
    ) -> Report:
        ranked = sorted(findings, key=lambda f: CONFIDENCE_ORDER.get(f.confidence, 3))
        summary = self._executive_summary(goal, ranked)

        charts_dir = run_dir / "charts"
        charts_dir.mkdir(exist_ok=True)
        chart_map = self._collect_charts(ranked, charts_dir)

        md = self.env.get_template("report.md.j2").render(
            goal=goal,
            summary=summary,
            findings=ranked,
            chart_map=chart_map,
            profile=profile,
            steps_run=steps_run,
            elapsed_s=elapsed_s,
            total_tokens=total_tokens,
        )
        md_path = run_dir / "report.md"
        md_path.write_text(md)

        html_path = run_dir / "report.html"
        html_path.write_text(self._to_html(md))

        log.info("reporter.composed", markdown=str(md_path), html=str(html_path))
        return Report(
            goal=goal,
            executive_summary=summary,
            findings=ranked,
            steps_run=steps_run,
            elapsed_s=round(elapsed_s, 1),
            total_tokens=total_tokens,
            markdown_path=str(md_path),
            html_path=str(html_path),
        )

    # ----------------------------------------------------------------

    def _executive_summary(self, goal: str, findings: list[Finding]) -> str:
        if not findings:
            return (
                "No findings were produced. The agent could not generate any "
                "successful analyses for this goal within budget — see the "
                "appendix and trace for what was attempted."
            )
        bullet = "\n".join(
            f"- [{f.confidence}] {f.headline} :: {f.detail}" for f in findings
        )
        try:
            return self.llm.complete(
                system=SUMMARY_SYSTEM,
                user=f"GOAL: {goal}\n\nFINDINGS (ranked):\n{bullet}",
                max_tokens=600,
            ).strip()
        except Exception as e:  # report must still render if the LLM fails
            log.error("reporter.summary_failed", error=str(e))
            top = findings[0]
            return f"Top finding: {top.headline} {top.detail}"

    def _collect_charts(self, findings: list[Finding], charts_dir: Path) -> dict[str, list[str]]:
        """Copy each finding's charts into charts/ and return finding-id ->
        relative paths (for <img> tags)."""
        chart_map: dict[str, list[str]] = {}
        for f in findings:
            rels: list[str] = []
            for i, src in enumerate(f.chart_paths):
                src_path = Path(src)
                if not src_path.exists():
                    continue
                dest = charts_dir / f"{f.hypothesis_id}_{i:02d}{src_path.suffix}"
                shutil.copyfile(src_path, dest)
                rels.append(f"charts/{dest.name}")
            chart_map[f.hypothesis_id] = rels
        return chart_map

    def _to_html(self, markdown_text: str) -> str:
        from markdown_it import MarkdownIt

        body = MarkdownIt("commonmark", {"html": True}).enable("table").render(markdown_text)
        css = (Path(__file__).parent / "templates" / "report.css").read_text()
        return (
            "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
            f"<title>EDA Report</title><style>{css}</style></head>"
            f"<body><main>{body}</main></body></html>"
        )
