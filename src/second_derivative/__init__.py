"""Second Derivative: calibrated market-risk probability scores tracked over time."""

import gc
import os

__version__ = "0.0.1"

# Long runs fork workers from a process that holds DuckDB threads. If a dropped connection still
# waits for the garbage collector then, a worker collects it, waits for threads that a fork does
# not copy, and hangs for good (a test run did, 2026-12-25). Collected before the fork, it cannot.
os.register_at_fork(before=gc.collect)
