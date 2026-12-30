"""A failed turn's notice is chosen from THIS turn, not from earlier session history.

Regression from a Telegram session: a failed turn was closed with the partial notice
("Some actions may already have run"), although the turn itself had no tool activity.
A synthetic or compacted result carries ``history_offset=0`` while ``messages`` still holds
earlier turns; slicing at 0 scanned a prior turn's tool round and picked the partial copy.
"""

from agent.turn_failure_copy import FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE
from gateway.run import GatewayRunner

_PRIOR_TOOL_TURN = [
    {"role": "user", "content": "earlier request"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call-prior", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
        ],
    },
    {"role": "tool", "tool_call_id": "call-prior", "content": "ok"},
    {"role": "assistant", "content": "done"},
]


def _notice(agent_result):
    runner = object.__new__(GatewayRunner)
    return runner._hmwa_failed_turn_notice(agent_result)


def test_failed_turn_notice_ignores_prior_tool_round_when_offset_reset():
    result = {
        "failed": True,
        "final_response": "",
        "messages": [
            *_PRIOR_TOOL_TURN,
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": ""},
        ],
        "history_offset": 0,
    }

    assert _notice(result) == FAILED_TURN_NOTICE


def test_failed_turn_notice_keeps_partial_when_current_turn_ran_tool():
    result = {
        "failed": True,
        "messages": [
            *_PRIOR_TOOL_TURN,
            {"role": "user", "content": "reset it"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call-current", "type": "function", "function": {"name": "reset", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call-current", "content": "done"},
        ],
        "history_offset": 0,
    }

    assert _notice(result) == PARTIAL_FAILED_TURN_NOTICE


def test_failed_turn_notice_honours_current_turn_user_index():
    messages = [*_PRIOR_TOOL_TURN, {"role": "user", "content": "hello"}]
    result = {
        "failed": True,
        "messages": messages,
        "history_offset": 0,
        "current_turn_user_idx": len(messages) - 1,
    }

    assert _notice(result) == FAILED_TURN_NOTICE
