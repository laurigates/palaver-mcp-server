"""Importing ``server`` configures logging without dropping other handlers (issue #270)."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SCRIPT = """
import logging
import sys


class CaptureHandler(logging.StreamHandler):
    '''Stands in for pytest's caplog handler, itself a StreamHandler subclass.'''


root = logging.getLogger()
capture = CaptureHandler()
console = logging.StreamHandler(sys.stderr)
root.addHandler(capture)
root.addHandler(console)

import server

assert capture in root.handlers, "importing server dropped a capture handler"
assert console not in root.handlers, "a second console handler would print lines twice"
assert sum(type(h) is logging.StreamHandler for h in root.handlers) == 1
"""


def test_import_keeps_capture_handlers_and_replaces_console_handlers(tmp_path):
    # A subprocess, because this session has usually imported server already.
    env = {**os.environ, "PAL_LOG_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
