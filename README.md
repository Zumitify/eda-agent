# Automated EDA Agent

**Give it a dataset and a goal in plain English. It profiles the data, forms
hypotheses, runs analyses, iterates, and writes a report with charts and the
code it used.**

```bash
eda run examples/churn.csv "figure out what drives customer churn"
```

The agent loops: it profiles the dataset, plans 3–5 ranked hypotheses, then
for each step generates Python, validates it statically, executes it in a
sandboxed subprocess, interprets the output into a structured finding, and
updates its plan — until the goal is answered or the budget runs out. The
result is `report.md` / `report.html` with an executive summary, ranked
findings, the exact code behind each one, and embedded charts.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-ant-...
```

Requires Python 3.11+.

## Usage

```bash
eda ping                                   # check LLM connectivity
eda profile examples/titanic.csv           # deterministic dataset profile
eda plan examples/titanic.csv "what drives survival"   # see the hypotheses
eda run  examples/titanic.csv "what drives survival"   # full agent run
eda run  big.csv "why did Q3 revenue drop" --sample 50000 --max-steps 6
```

Large files are refused unless you pass an explicit `--sample N` — the agent
never subsamples silently, since that would change the answers.

## How it works

```
profile (deterministic)                       pandas/numpy, no LLM
  └─> initial plan                            LLM: 3-5 ranked hypotheses
        └─> AGENT LOOP (per step)
              pick highest-priority pending hypothesis
              generate Python                 LLM, grounded on the profile
              validate                        AST allowlist/denylist, column check
              execute                         subprocess -I + rlimits + timeout
              interpret -> Finding            LLM + regex faithfulness check
              update plan                     follow-ups added, dead ends dropped
        └─> compose report                    one constrained LLM call + Jinja
```

Three LLM calls per step. The loop stops on any of: `max_steps`, wall-clock
budget, token budget, no pending hypotheses, or the interpreter declaring the
goal answered.

### Faithfulness

Every number the interpreter cites must appear verbatim (or as a rounding) in
the actual stdout/result of the analysis. Unverifiable numbers downgrade the
finding to low confidence and are flagged in the report. The executive
summary is prompted to make no claims beyond the findings.

### Run artifacts

Every run is fully reproducible and debuggable:

```
runs/2026-06-05_14-23-11/
├── profile.json
├── plan.json
├── steps/01_h001/{code.py, stdout.txt, result.json, finding.json, scratch/}
├── trace.jsonl          # one line per profile/plan/codegen/execute/finding event
├── charts/
├── report.md
└── report.html
```

## Configuration

`config.yaml`:

```yaml
budget:
  max_steps: 8
  max_wall_clock_s: 300
  max_total_tokens: 200000
sandbox:
  cpu_seconds: 30
  memory_mb: 1024
  timeout_s: 60
  allow_imports: [pandas, numpy, scipy, sklearn, matplotlib, seaborn, statsmodels]
llm:
  provider: anthropic
  model: claude-sonnet-4-6
output_dir: ./runs
```

## Security model (read this)

Generated code is screened by an AST validator (import allowlist; `eval` /
`exec` / `open` / `os` / `subprocess` / network modules denied; dunder
escape patterns blocked) and then executed in a subprocess started with
`python -I`, resource limits (CPU, address space, file size), a wall-clock
timeout, and a scratch working directory.

**This is defense in depth for a single-user CLI tool where you supplied
both the dataset and the goal — not a hard security boundary.** If this ever
becomes multi-tenant or runs untrusted goals, move execution into Docker (or
an equivalent container/VM sandbox) as the v2 hardening step.

## Examples

`examples/` contains three generated datasets with known planted signals
(see `scripts/make_examples.py`):

| Dataset       | Planted signal                                            |
|---------------|-----------------------------------------------------------|
| `titanic.csv` | female ≫ male survival; 1st class > 3rd class             |
| `churn.csv`   | short tenure + month-to-month contract + support calls    |
| `sales.csv`   | Q4 seasonality; promo lift; north region underperforms    |

`scripts/smoke_eval.py` runs the agent across 9 dataset × goal combinations
and writes a scorecard you fill in by eyeballing the reports
(*found the signal? avoided spurious claims? readable charts?*). Save the
scored JSONs to compare prompt/model changes over time.

## Development

```bash
pytest                  # 67 tests: unit (profiler, sandbox, planner,
                        # codegen, interpreter) + integration (full loop
                        # with a scripted LLM and the real sandbox)
```

The integration tests mock only the LLM; profiling, validation, subprocess
execution, charting, and report rendering are all real.

## Scope

In: CSV/Parquet, single dataset per run, natural-language goals,
pandas/scipy/sklearn/statsmodels analyses, HTML+Markdown reports, budgets.

Out: multi-file joins, forecasting as a goal, shipping trained models,
multi-user/web service. The agent fits small models only to reason about
feature importance.
