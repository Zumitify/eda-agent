"""Static AST validation of generated analysis code.

Walks the parse tree and rejects:
- imports outside the allowlist
- calls to / references of denied names (eval, exec, open, ...)
- dunder attribute access patterns used in sandbox escapes
- references to columns that don't exist in the profile (optional check)
"""

from __future__ import annotations

import ast

from eda_agent.models import ValidationResult

DEFAULT_ALLOW_IMPORTS = frozenset(
    {"pandas", "numpy", "scipy", "sklearn", "matplotlib", "seaborn", "statsmodels", "math", "json", "re", "itertools", "collections", "warnings"}
)

DENY_NAMES = frozenset(
    {
        "eval", "exec", "compile", "__import__", "open", "input",
        "breakpoint", "globals", "locals", "vars", "memoryview",
    }
)

DENY_MODULES = frozenset(
    {
        "os", "sys", "subprocess", "socket", "requests", "urllib", "http",
        "shutil", "pathlib", "pickle", "ctypes", "importlib", "builtins",
        "multiprocessing", "threading", "signal", "resource", "tempfile",
    }
)

DENY_ATTRIBUTES = frozenset(
    {
        "__class__", "__bases__", "__subclasses__", "__mro__", "__globals__",
        "__builtins__", "__code__", "__closure__", "__getattribute__",
        "__init_subclass__", "__reduce__", "__reduce_ex__",
    }
)

# os.system-style attribute chains worth naming explicitly in errors
DENY_QUALIFIED = frozenset({"os.system", "os.popen", "os.exec", "pd.read_pickle"})


def validate_code(
    source: str,
    allow_imports: frozenset[str] | set[str] | list[str] | None = None,
    known_columns: list[str] | None = None,
) -> ValidationResult:
    allow = frozenset(allow_imports) if allow_imports else DEFAULT_ALLOW_IMPORTS
    # stdlib helpers are always fine alongside the configured data libraries
    allow = allow | {"math", "json", "re", "itertools", "collections", "warnings"}
    errors: list[str] = []

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return ValidationResult(ok=False, errors=[f"syntax error: {e}"])

    for node in ast.walk(tree):
        # --- imports -------------------------------------------------
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in DENY_MODULES:
                    errors.append(f"import of denied module '{alias.name}'")
                elif root not in allow:
                    errors.append(f"import '{alias.name}' not in allowlist {sorted(allow)}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in DENY_MODULES:
                errors.append(f"import from denied module '{node.module}'")
            elif root and root not in allow:
                errors.append(f"import from '{node.module}' not in allowlist")

        # --- denied bare names ----------------------------------------
        elif isinstance(node, ast.Name) and node.id in DENY_NAMES:
            errors.append(f"use of denied name '{node.id}'")

        # --- denied attribute access ----------------------------------
        elif isinstance(node, ast.Attribute):
            if node.attr in DENY_ATTRIBUTES:
                errors.append(f"denied attribute access '.{node.attr}'")
            qual = _qualified_name(node)
            if qual and any(qual.startswith(d) for d in DENY_QUALIFIED):
                errors.append(f"denied call pattern '{qual}'")

    # --- column references (best-effort) ------------------------------
    if known_columns is not None:
        known = set(known_columns)
        # Columns the code itself creates (df["new"] = ...) are legitimate.
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    created = _subscript_string_key(t)
                    if created is not None:
                        known.add(created)
        for node in ast.walk(tree):
            col = _subscript_string_key(node)
            if col is not None and col not in known and not _looks_like_derived(col):
                errors.append(f"references unknown column '{col}'")

    # dedupe, preserve order
    seen: set[str] = set()
    unique = [e for e in errors if not (e in seen or seen.add(e))]
    return ValidationResult(ok=not unique, errors=unique)


def _qualified_name(node: ast.Attribute) -> str | None:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _subscript_string_key(node: ast.AST) -> str | None:
    """Return the string key of a `df["col"]` subscript, else None."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "df"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value
    return None


def _looks_like_derived(col: str) -> bool:
    """Heuristic: codegen often creates derived columns (df['x_bin'] = ...).
    Don't flag names that contain common derived suffixes."""
    derived = ("_bin", "_bucket", "_group", "_flag", "_pct", "_rate", "_norm", "_log")
    return any(col.endswith(s) for s in derived)
