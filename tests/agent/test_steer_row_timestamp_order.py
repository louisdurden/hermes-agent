"""A mid-turn steer row is stamped when delivered, not when the transcript is flushed.

Regression from a Telegram session: the OUT-OF-BAND steer row of a turn carried a timestamp later
than the closing assistant reply of that same turn. ``steer_user_row`` returned a row with no
timestamp, so persistence stamped it at the later flush and a time-ordered reader showed the steer
as a stray follow-up after the turn had already closed.
"""

import time
from types import SimpleNamespace

from agent import agent_runtime_helpers
from agent.message_metadata import append_message
from agent.prompt_builder import steer_user_row
from agent.turn_iteration_prep import _deliver_pending_steer_at_tool_tail


def test_steer_row_is_stamped_at_creation():
    before = time.time()
    row = steer_user_row("sigue con el gate")
    after = time.time()

    assert isinstance(row.get("timestamp"), float)
    assert before <= row["timestamp"] <= after


class _Agent:
    def __init__(self, text):
        self._text = text

    def _drain_pending_steer(self):
        text, self._text = self._text, ""
        return text


def _tool_batch():
    return [
        {"role": "user", "content": "revisa el gateway"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]


def _assert_steer_precedes_closing_reply(messages):
    steer = next(m for m in messages if m.get("display_kind") == "steer")
    closing = messages[-1]
    assert closing["role"] == "assistant" and closing.get("display_kind") is None
    assert isinstance(steer.get("timestamp"), float)
    assert steer["timestamp"] <= closing["timestamp"]


def test_steer_after_tool_batch_loads_before_the_closing_reply(monkeypatch):
    monkeypatch.setattr(
        agent_runtime_helpers, "_ra",
        lambda: SimpleNamespace(logger=SimpleNamespace(info=lambda *a, **k: None)),
    )
    messages = _tool_batch()
    agent_runtime_helpers.apply_pending_steer_to_tool_results(
        _Agent("deja de tocar el gateway"), messages, 1,
    )
    append_message(messages, {"role": "assistant", "content": "listo"})

    _assert_steer_precedes_closing_reply(messages)


def test_pre_api_steer_drain_loads_before_the_closing_reply():
    messages = _tool_batch()
    assert _deliver_pending_steer_at_tool_tail(_Agent("sigue"), messages)
    append_message(messages, {"role": "assistant", "content": "listo"})

    _assert_steer_precedes_closing_reply(messages)
