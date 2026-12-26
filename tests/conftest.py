"""Shared by every test."""

import gc
import os

# A test process holds dozens of DuckDB threads. If it forks workers while a dropped connection
# still waits for the garbage collector, the worker collects it, waits for threads that a fork
# does not copy, and hangs for good (seen 2026-12-25). Collected before the fork, it cannot.
os.register_at_fork(before=gc.collect)
