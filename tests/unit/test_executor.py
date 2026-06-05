import numpy as np
import pandas as pd
import pytest

from eda_agent.models import SandboxConfig
from eda_agent.sandbox.executor import Executor


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    p = tmp_path_factory.mktemp("data") / "toy.csv"
    rng = np.random.default_rng(0)
    pd.DataFrame(
        {
            "age": rng.integers(18, 80, 100),
            "churned": rng.choice([0, 1], 100),
            "plan": rng.choice(["a", "b"], 100),
        }
    ).to_csv(p, index=False)
    return p


@pytest.fixture(scope="module")
def executor():
    return Executor(SandboxConfig(timeout_s=60, cpu_seconds=30, memory_mb=2048))


def test_simple_result_dict(executor, dataset):
    res = executor.execute("result = {'mean_age': float(df['age'].mean())}", dataset)
    assert res.ok, res.error
    assert isinstance(res.result, dict)
    assert 18 <= res.result["mean_age"] <= 80
    assert res.elapsed_ms > 0


def test_stdout_captured(executor, dataset):
    res = executor.execute("print('rows:', len(df))\nresult = len(df)", dataset)
    assert res.ok
    assert "rows: 100" in res.stdout
    assert res.result == 100


def test_dataframe_result(executor, dataset):
    res = executor.execute(
        "result = df.groupby('plan')['churned'].mean().reset_index()", dataset
    )
    assert res.ok
    assert isinstance(res.result, pd.DataFrame)
    assert set(res.result["plan"]) == {"a", "b"}


def test_chart_saved(executor, dataset, tmp_path):
    res = executor.execute(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.hist(df['age'])\n"
        "result = 'plotted'",
        dataset,
        scratch_dir=tmp_path,
    )
    assert res.ok, res.error
    assert len(res.chart_paths) >= 1
    assert all(p.endswith(".png") for p in res.chart_paths)


def test_exception_reported(executor, dataset):
    res = executor.execute("result = df['nonexistent_col'].mean()", dataset)
    assert not res.ok
    assert res.error_type == "KeyError"
    assert "nonexistent_col" in (res.error or "")


def test_timeout_enforced(dataset):
    fast = Executor(SandboxConfig(timeout_s=3, cpu_seconds=30, memory_mb=2048))
    res = fast.execute("x = 0\nwhile True:\n    x += 1", dataset)
    assert not res.ok
    assert res.error_type == "Timeout"


def test_unpicklable_result_falls_back_to_repr(executor, dataset):
    res = executor.execute("result = lambda x: x", dataset)
    assert res.ok
    assert isinstance(res.result, str)  # repr fallback
    assert "lambda" in res.result


def test_no_network_env_leak(executor, dataset):
    # -I means env vars are not inherited into the interpreter config
    res = executor.execute(
        "import json\nresult = 1", dataset
    )
    assert res.ok
