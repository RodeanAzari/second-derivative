"""Forked workers must not hang on a database connection the parent dropped (2026-12-25)."""

import subprocess
import sys

# In a process of its own: a hang here must not take the test run with it. The child collects a
# dropped connection held in a reference cycle, as a worker does when its own collector runs.
SCRIPT = """
import gc, os, signal, sys
import duckdb
import {module}

gc.disable()

class Holder: pass

def leave():
    h = Holder()
    h.me, h.con = h, duckdb.connect(config={{"threads": 4}})
    h.con.execute("SELECT count(*) FROM range(1000000)").fetchall()

leave()
pid = os.fork()
if pid == 0:
    signal.alarm(5)
    gc.collect()
    os._exit(0)
_, status = os.waitpid(pid, 0)
print("hung" if os.WIFSIGNALED(status) else "finished", flush=True)
os._exit(0)
"""


def _run(module: str) -> str:
    cmd = [sys.executable, "-W", "ignore", "-c", SCRIPT.format(module=module)]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)  # noqa: S603
    return done.stdout.strip()


def test_a_forked_worker_survives_a_dropped_connection() -> None:
    assert _run("second_derivative") == "finished"


def test_the_hang_is_real_without_the_package() -> None:
    # If this ever says "finished", DuckDB no longer hangs and the guard can go.
    assert _run("json") == "hung"
