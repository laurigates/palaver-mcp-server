"""Send a thread's history as role messages (prompt-caching Stage D, #197).

GPT-5.6+ caches the whole previous request and reuses it only when the next
request starts with it, message for message: changing or extending the last
message, or diverging after an earlier message boundary, reads nothing (probe on
gpt-6-luna, 2026-11-28; docs/prompt-caching.md). The rendered history (Stages A
and B) puts every turn in one user message that grows on each request, so those
models never read their cache and pay the write premium on every call.

Here each turn's user message is kept exactly as it was sent (``sent_prompt`` on
the reply's ``model_metadata``) and replayed, followed by the reply, so request
j+1 is request j plus two messages. On for providers that declare
``SUPPORTS_MESSAGE_HISTORY`` unless ``PAL_MESSAGE_HISTORY=false``; anything this
cannot replay (a reply without its sent prompt, a cross-tool or chained thread)
falls back to the rendered history.

The rendered history reads files from disk on every request. A replayed message
keeps the version it was sent with, so a file that changed since is sent again
with the new input (:func:`sent_file_state`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from utils.conversation_memory import ThreadContext, _compaction_start
from utils.env import get_env

MESSAGE_HISTORY_ENV = "PAL_MESSAGE_HISTORY"
#: model_metadata key holding the user message exactly as it was sent for that reply.
SENT_PROMPT_KEY = "sent_prompt"


def message_history_enabled(provider: Any) -> bool:
    if (get_env(MESSAGE_HISTORY_ENV) or "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    return bool(getattr(provider, "SUPPORTS_MESSAGE_HISTORY", False))


def build_history_messages(
    context: ThreadContext,
    *,
    tool_name: str,
    history_budget: int | None = None,
    estimate_tokens: Callable[[str], int] | None = None,
) -> list[dict[str, str]] | None:
    """The thread's earlier exchanges as ``user``/``assistant`` messages, or None to fall back.

    The last user turn (the request being answered) is not included: the caller
    sends it as the new input.

    With ``history_budget`` and ``estimate_tokens``, the oldest exchanges are
    compacted away by ``_compaction_start``, the same replayed rule the rendered
    history uses (#195, #283). An exchange (sent prompt plus reply) is dropped
    whole, and between compactions each request still extends the previous one.
    A budget that holds no exchange at all falls back too: the rendered history
    can still show the reply without the files.
    """
    if context.parent_thread_id:
        return None
    replies = [turn for turn in context.turns if turn.role == "assistant"]
    if not replies:
        return None
    messages: list[dict[str, str]] = []
    for reply in replies:
        sent = (reply.model_metadata or {}).get(SENT_PROMPT_KEY)
        if not isinstance(sent, str) or reply.tool_name != tool_name:
            return None
        messages.append({"role": "user", "content": sent})
        messages.append({"role": "assistant", "content": reply.content})
    if history_budget is None or estimate_tokens is None:
        return messages
    exchange_tokens = [
        estimate_tokens(messages[i]["content"]) + estimate_tokens(messages[i + 1]["content"])
        for i in range(0, len(messages), 2)
    ]
    start = _compaction_start(exchange_tokens, history_budget)
    return messages[2 * start :] or None


def sent_file_state(messages: list[dict[str, str]], path: str, block: str) -> Literal["absent", "current", "changed"]:
    """How the replayed messages hold ``path``, whose content now formats as ``block``.

    Read from the messages themselves, so a file whose exchange was compacted
    away, or that never fitted its request, counts as absent.
    """
    header = f"--- BEGIN FILE: {path} ---\n"
    for message in reversed(messages):
        if message["role"] != "user":
            continue
        at = message["content"].rfind(header)
        if at >= 0:
            return "current" if message["content"].startswith(block.strip("\n"), at) else "changed"
    return "absent"
