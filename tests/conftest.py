"""Shared pytest session bootstrap for cross-platform deterministic test execution.

Preloads ``lightgbm`` before ``pandas`` / ``pyarrow`` so native Windows DLL
initialization never conflicts with PyArrow regardless of test collection order,
and configures ``LOKY_MAX_CPU_COUNT`` to avoid ``wmic`` subprocess warnings.
"""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import lightgbm  # noqa: E402, F401
