"""Backtest execution engine -- C++20 core with Python bindings."""

from enum import IntEnum

from backtest_engine._core import EXIT_REASONS, hello, run_engine

ExitReason = IntEnum("ExitReason", EXIT_REASONS)

__all__ = ["ExitReason", "hello", "run_engine"]
