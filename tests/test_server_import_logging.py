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

# Several tests reload server; its own handlers must not pile up.
import importlib
from logging.handlers import RotatingFileHandler

first = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]
importlib.reload(server)
second = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]
assert len(first) == len(second) == 1, (first, second)
assert first[0] is not second[0]
assert first[0].stream is None, "the replaced log file was left open"
assert capture in root.handlers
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


PAYLOAD_SCRIPT = """
import logging

import httpx
from openai import OpenAI

import server

reply = {
    "id": "x", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
}
transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
client = OpenAI(api_key="k", base_url="http://test/v1", http_client=httpx.Client(transport=transport))
client.chat.completions.create(model="m", messages=[{"role": "user", "content": "SENTINEL-PROMPT"}])
logging.getLogger("tools.chat").debug("PAL-DEBUG-RECORD")
"""


def test_debug_log_has_no_request_payload(tmp_path):
    # At DEBUG the OpenAI SDK logs the whole request body (issue #310).
    env = {**os.environ, "PAL_LOG_DIR": str(tmp_path), "LOG_LEVEL": "DEBUG"}
    result = subprocess.run(
        [sys.executable, "-c", PAYLOAD_SCRIPT],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    log = (tmp_path / "mcp_server.log").read_text()
    assert "PAL-DEBUG-RECORD" in log
    assert "SENTINEL-PROMPT" not in log + result.stderr
