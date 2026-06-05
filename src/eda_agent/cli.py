"""Typer CLI entry point: `eda`."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(
    name="eda",
    help="Automated EDA agent: give it a dataset and a goal, get a report.",
    no_args_is_help=True,
)

CONFIG_OPT = typer.Option("config.yaml", "--config", "-c", help="Path to config.yaml")


def _load_config(config_path: str):
    from eda_agent.models import AgentConfig

    p = Path(config_path)
    if p.exists():
        return AgentConfig.from_yaml(p)
    return AgentConfig()


@app.command()
def ping(config: str = CONFIG_OPT) -> None:
    """Check that the LLM is reachable."""
    from eda_agent.llm import LLMClient

    cfg = _load_config(config)
    client = LLMClient(cfg.llm)
    reply = client.ping()
    typer.echo(f"model={cfg.llm.model} reply={reply!r} tokens={client.total_tokens}")


@app.command()
def profile(
    dataset: Path = typer.Argument(..., exists=True, help="CSV or Parquet file"),
    sample: int = typer.Option(0, "--sample", help="Sample N rows (0 = no sampling)"),
) -> None:
    """Print a structured profile of the dataset."""
    from eda_agent.profiler import profile_dataset

    prof = profile_dataset(dataset, sample_rows=sample or None)
    typer.echo(prof.compact_view())


@app.command()
def plan(
    dataset: Path = typer.Argument(..., exists=True, help="CSV or Parquet file"),
    goal: str = typer.Argument(..., help="Analysis goal in plain English"),
    config: str = CONFIG_OPT,
    sample: int = typer.Option(0, "--sample", help="Sample N rows (0 = no sampling)"),
) -> None:
    """Generate and print the initial analysis plan for a goal."""
    from eda_agent.llm import LLMClient
    from eda_agent.planner import Planner
    from eda_agent.profiler import profile_dataset

    cfg = _load_config(config)
    prof = profile_dataset(dataset, sample_rows=sample or None)
    planner = Planner(LLMClient(cfg.llm))
    p = planner.initial_plan(goal, prof)
    typer.echo(f"goal: {p.goal}")
    for h in sorted(p.hypotheses, key=lambda h: -h.priority):
        typer.echo(f"  [{h.priority:.2f}] ({h.analysis_type}) {h.question}")
        typer.echo(f"         columns={h.target_columns}  -- {h.rationale}")


@app.command()
def run(
    dataset: Path = typer.Argument(..., exists=True, help="CSV or Parquet file"),
    goal: str = typer.Argument(..., help="Analysis goal in plain English"),
    config: str = CONFIG_OPT,
    sample: int = typer.Option(0, "--sample", help="Sample N rows (0 = no sampling)"),
    max_steps: int = typer.Option(0, "--max-steps", help="Override budget.max_steps"),
) -> None:
    """Run the full agent loop and produce a report."""
    from eda_agent.agent import Agent
    from eda_agent.llm import LLMClient

    cfg = _load_config(config)
    if max_steps:
        cfg.budget.max_steps = max_steps
    agent = Agent(cfg, LLMClient(cfg.llm))
    report = agent.run(dataset, goal, sample_rows=sample or None)
    typer.echo("")
    typer.echo(f"steps run : {report.steps_run}")
    typer.echo(f"elapsed   : {report.elapsed_s:.1f}s")
    typer.echo(f"tokens    : {report.total_tokens}")
    typer.echo(f"report    : {report.markdown_path}")
    typer.echo(f"            {report.html_path}")


if __name__ == "__main__":
    app()
