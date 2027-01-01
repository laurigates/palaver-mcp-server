"""Stage D end to end: a 6-turn chat with files, through server.py and the strict stub.

With message history on, every request must be the previous request plus
the reply and the new input, message for message, which is the only shape GPT-5.6+
reads its cache from (tests/test_message_history.py). The control run with
``PAL_MESSAGE_HISTORY=false`` keeps the rendered single-message history.

Runs in a subprocess: the harness imports ``server`` with its own environment.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

SCRIPT = r"""
import asyncio, json, os, sys, tempfile
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "scripts"))
os.environ["PAL_MESSAGE_HISTORY"] = sys.argv[2]
import cache_prefix as cp
root = Path(tempfile.mkdtemp())
fixtures = root / "fixtures"; fixtures.mkdir()
cp.write_fixtures(fixtures)
h = cp.Harness(fixtures)
h.start_server(root / "state")
from providers.custom import CustomProvider
CustomProvider.SUPPORTS_MESSAGE_HISTORY = True  # the stub is served by the Custom provider
files = sorted(str(p) for p in fixtures.iterdir() if p.is_file())
requests = asyncio.run(h.chat_thread([f"question {i}" for i in range(1, 7)], {1: files[:1], 4: files[1:2]}))
print(json.dumps([r["messages"] for r in requests]))
"""


#: One thread that attaches a file, edits it before turn 3 without attaching it again,
#: deletes it before turn 5, and gets an empty first answer on turn 4.
EDIT_SCRIPT = (
    SCRIPT[: SCRIPT.index("files = sorted")]
    + r"""
os.environ["PAL_TRANSCRIPTS"] = "true"
edited = fixtures / "watched.py"
edited.write_text("VERSION-ONE\n")
calls = []
real = CustomProvider.generate_content
async def generate_content(self, **kwargs):
    calls.append(kwargs)
    response = await real(self, **kwargs)
    if len(calls) == 4:
        response.content = ""
        response.metadata["finish_reason"] = "STOP"
    return response
CustomProvider.generate_content = generate_content
requests = asyncio.run(h.chat_thread(
    [f"question {i}" for i in range(1, 6)],
    {1: [str(edited)]},
    before_turn={3: lambda: edited.write_text("VERSION-TWO\n"), 5: edited.unlink},
))
transcripts = "".join(p.read_text() for p in root.rglob("*.jsonl"))
print(json.dumps({"requests": [r["messages"] for r in requests], "transcripts": transcripts}))
"""
)


def _run(flag: str, script: str = SCRIPT):
    completed = subprocess.run(
        [sys.executable, "-c", script, str(REPO), flag], capture_output=True, text=True, check=True, timeout=120
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _file_blocks(messages: list[dict]) -> int:
    return sum(str(m["content"]).count("--- BEGIN FILE:") for m in messages)


def test_each_request_appends_to_the_previous_one():
    requests = _run("true")
    for previous, current in zip(requests, requests[1:], strict=False):
        assert current[: len(previous)] == previous
        assert [m["role"] for m in current[len(previous) :]] == ["assistant", "user"]
    # Each file is sent once, in the message of the turn that attached it.
    assert _file_blocks(requests[-1]) == 2


def test_turned_off_history_stays_one_message():
    requests = _run("false")
    assert all(len(messages) == 2 for messages in requests)


def test_edited_file_and_empty_reply():
    result = _run("true", EDIT_SCRIPT)
    first, second, edited, empty, retry, last = result["requests"]

    # The edit reaches the model on the next turn although nobody attached the file again.
    assert "VERSION-ONE" in first[-1]["content"]
    assert "VERSION" not in second[-1]["content"]
    assert "VERSION-TWO" in edited[-1]["content"]
    assert "replaces the earlier one" in edited[-1]["content"]
    assert edited[: len(second)] == second
    assert "VERSION" not in empty[-1]["content"]

    # The retry after an empty reply keeps the history, and the next turn replays the retry.
    assert retry[:-1] == empty[:-1]
    assert "substantive response" in retry[-1]["content"]
    assert last[: len(retry)] == retry
    assert "VERSION" not in last[-1]["content"]

    # Transcripts name attached files; they do not copy them.
    assert "watched.py" in result["transcripts"]
    assert "VERSION-" not in result["transcripts"]
