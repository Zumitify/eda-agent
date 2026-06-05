"""Sandbox: static validation + isolated subprocess execution.

This is defense in depth for a single-user CLI tool, not a hard security
boundary. Docker isolation is the documented hardening step for any
multi-tenant deployment (see README).
"""

from eda_agent.sandbox.executor import Executor
from eda_agent.sandbox.validator import validate_code

__all__ = ["Executor", "validate_code"]
