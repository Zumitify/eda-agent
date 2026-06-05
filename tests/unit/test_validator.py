from eda_agent.sandbox.validator import validate_code


def ok(src, **kw):
    r = validate_code(src, **kw)
    assert r.ok, r.errors
    return r


def bad(src, fragment, **kw):
    r = validate_code(src, **kw)
    assert not r.ok
    assert any(fragment in e for e in r.errors), r.errors
    return r


def test_clean_pandas_code_passes():
    ok(
        "import pandas as pd\n"
        "import numpy as np\n"
        "result = df.groupby('plan')['churned'].mean().to_dict()\n"
    )


def test_allowed_imports_pass():
    ok("import scipy.stats\nfrom sklearn.ensemble import RandomForestClassifier\n")


def test_disallowed_import_rejected():
    bad("import os\n", "denied module 'os'")
    bad("import subprocess\n", "denied module 'subprocess'")
    bad("from socket import socket\n", "denied module 'socket'")
    bad("import requests\n", "denied module 'requests'")


def test_unknown_import_rejected():
    bad("import flask\n", "not in allowlist")


def test_denied_names_rejected():
    bad("eval('1+1')\n", "denied name 'eval'")
    bad("exec('x=1')\n", "denied name 'exec'")
    bad("open('/etc/passwd')\n", "denied name 'open'")
    bad("__import__('os')\n", "denied name '__import__'")


def test_dunder_escape_patterns_rejected():
    bad("().__class__.__bases__[0].__subclasses__()\n", "__class__")
    bad("(lambda: 0).__globals__\n", "__globals__")


def test_syntax_error_rejected():
    bad("def broken(:\n", "syntax error")


def test_known_columns_enforced():
    cols = ["age", "churned"]
    ok("result = df['age'].mean()\n", known_columns=cols)
    bad("result = df['salary'].mean()\n", "unknown column 'salary'", known_columns=cols)


def test_created_columns_allowed():
    cols = ["age"]
    ok(
        "df['age_squared'] = df['age'] ** 2\n"
        "result = df['age_squared'].mean()\n",
        known_columns=cols,
    )


def test_derived_suffix_columns_allowed():
    ok("result = df['age_bin'].value_counts()\n", known_columns=["age"])


def test_custom_allowlist():
    bad("import seaborn\n", "not in allowlist", allow_imports={"pandas"})
    ok("import pandas\nimport json\n", allow_imports={"pandas"})  # stdlib helpers always ok


def test_multiple_errors_collected():
    r = validate_code("import os\neval('x')\nopen('f')\n")
    assert not r.ok
    assert len(r.errors) == 3
