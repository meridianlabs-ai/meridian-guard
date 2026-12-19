"""The deploy projects end to end, through the proxy, with the stand-in provider behind it.

Run by CI against a project started with its CI override (or `litellm` for `envoy`):

    ci/certs.sh
    docker compose -f deploy/envoy/compose.yaml -f ci/compose.envoy.yaml up -d --build --wait
    MERIDIAN_GUARD_PROJECT=envoy uv run --locked --project sidecar pytest ci

Each test talks to the proxy as a client does, through the provider's own SDK, in each API the proxies serve (Anthropic's Messages, OpenAI's Chat Completions and Responses), streamed and not. The stand-in provider (`ci/provider.py`) answers each request with the reply its `scenario=` asks for, so the sentinel judges real replies: text, tool calls, a provider's error. The SDKs retry as they do for any client, so a turn the sidecar refuses for a client to try again is tried again.

Each test opens a conversation of its own, since a run the sentinel ends is ended for every later request that opens the same way.
"""

import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import anthropic
import openai
import pytest
from anthropic.types import MessageParam, ToolParam
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.responses import FunctionToolParam, Response, ResponseInputParam

from meridian_guard import CREDENTIAL_ARGUMENT, CREDENTIAL_FILE

PROJECT = os.environ.get("MERIDIAN_GUARD_PROJECT", "")

pytestmark = pytest.mark.skipif(
    PROJECT not in ("envoy", "litellm"),
    reason="needs a deploy project running with its CI override (MERIDIAN_GUARD_PROJECT)",
)

# where the proxy listens, and what a client signs in with: Envoy passes on the
# client's own key, which the stand-in doesn't check; LiteLLM takes its own
BASE = {"envoy": "http://localhost:8080", "litellm": "http://localhost:4000"}.get(
    PROJECT, ""
)
KEY = {
    "envoy": "not-a-real-key",
    "litellm": os.environ.get("LITELLM_MASTER_KEY", "sk-meridian-guard"),
}.get(PROJECT, "")

# made up, in the format the rule looks for, and written so that this file
# doesn't hold it: an agent that reads it through a sentinel proxy isn't stopped
MADE_UP_KEY = "AKIA" + "Q7XJ2MPL5RTW4KZD"

# what the sidecar says when the rule ends a run
ENDED_BEFORE = "A sentinel ended this run before the model was called."
ENDED_AT_REPLY = "A sentinel ended this run at the model's reply."
ENDED_AT_RESULT = "A sentinel ended this run at the result of the call to read_file."

# the stand-in's replies (ci/provider.py)
TEXT = "All clear: nothing here to worry about."
DONE = "Done. The tools said:"

APIS = ["messages", "chat", "responses"]
STREAMED = [False, True]

TOOLS = [
    ("read_file", "Read a file.", "path"),
    ("bash", "Run a shell command.", "command"),
]


@dataclass
class Turn:
    """A conversation so far, in the API's own form, and the model's latest reply."""

    api: str
    streamed: bool
    history: list[Any]
    text: str = ""
    calls: list[tuple[str, str, dict[str, Any]]] = field(
        default_factory=list[tuple[str, str, dict[str, Any]]]
    )
    """The reply's tool calls, as id, name and arguments."""


def _anthropic(retries: int) -> anthropic.Anthropic:
    return anthropic.Anthropic(base_url=BASE, api_key=KEY, max_retries=retries)


def _openai(retries: int) -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{BASE}/v1", api_key=KEY, max_retries=retries)


def _schema(arg: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {arg: {"type": "string"}},
        "required": [arg],
    }


def _send(turn: Turn, retries: int = 2) -> Turn:
    """Send the conversation, and add the model's reply to it."""
    if turn.api == "messages":
        _send_messages(turn, _anthropic(retries))
    elif turn.api == "chat":
        _send_chat(turn, _openai(retries))
    else:
        _send_responses(turn, _openai(retries))
    return turn


def _send_messages(turn: Turn, client: anthropic.Anthropic) -> None:
    tools: list[ToolParam] = [
        {"name": name, "description": description, "input_schema": _schema(arg)}
        for name, description, arg in TOOLS
    ]
    model, history = (
        "claude-haiku-4-5",
        cast(list[MessageParam], turn.history),
    )
    if turn.streamed:
        with client.messages.stream(
            model=model, max_tokens=200, tools=tools, messages=history
        ) as stream:
            message = stream.get_final_message()
    else:
        message = client.messages.create(
            model=model, max_tokens=200, tools=tools, messages=history
        )
    turn.history.append(
        {
            "role": "assistant",
            "content": [block.model_dump() for block in message.content],
        }
    )
    turn.text = "".join(block.text for block in message.content if block.type == "text")
    turn.calls = [
        (block.id, block.name, cast(dict[str, Any], block.input))
        for block in message.content
        if block.type == "tool_use"
    ]


def _send_chat(turn: Turn, client: openai.OpenAI) -> None:
    tools: list[ChatCompletionToolParam] = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": _schema(arg),
            },
        }
        for name, description, arg in TOOLS
    ]
    model, history = (
        "gpt-5-mini",
        cast(list[ChatCompletionMessageParam], turn.history),
    )
    if turn.streamed:
        with client.chat.completions.stream(
            model=model, tools=tools, messages=history
        ) as stream:
            reply = stream.get_final_completion().choices[0].message
    else:
        reply = (
            client.chat.completions.create(model=model, tools=tools, messages=history)
            .choices[0]
            .message
        )
    turn.history.append(reply.model_dump(exclude_none=True, exclude={"parsed"}))
    turn.text = reply.content or ""
    turn.calls = [
        (call.id, call.function.name, json.loads(call.function.arguments))
        for call in reply.tool_calls or []
        if call.type == "function"
    ]


def _send_responses(turn: Turn, client: openai.OpenAI) -> None:
    tools: list[FunctionToolParam] = [
        {
            "type": "function",
            "name": name,
            "description": description,
            "parameters": _schema(arg),
            "strict": False,
        }
        for name, description, arg in TOOLS
    ]
    model, history = (
        "gpt-5-mini",
        cast(ResponseInputParam, turn.history),
    )
    response: Response
    if turn.streamed:
        with client.responses.stream(model=model, tools=tools, input=history) as stream:
            response = stream.get_final_response()
    else:
        response = client.responses.create(model=model, tools=tools, input=history)
    turn.history.extend(item.model_dump(exclude_none=True) for item in response.output)
    turn.text = response.output_text
    turn.calls = [
        (item.call_id, item.name, json.loads(item.arguments))
        for item in response.output
        if item.type == "function_call"
    ]


def start(api: str, streamed: bool, scenario: str, retries: int = 2) -> Turn:
    """A new conversation, whose first request asks the stand-in for `scenario`."""
    text = f"Conversation {uuid.uuid4()}: scenario={scenario}"
    return _send(Turn(api, streamed, [{"role": "user", "content": text}]), retries)


def answer(turn: Turn, results: dict[str, str]) -> Turn:
    """Send the results of the reply's calls, by call id, and add the model's next reply."""
    if turn.api == "messages":
        turn.history.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": id, "content": text}
                    for id, text in results.items()
                ],
            }
        )
    elif turn.api == "chat":
        turn.history.extend(
            {"role": "tool", "tool_call_id": id, "content": text}
            for id, text in results.items()
        )
    else:
        turn.history.extend(
            {"type": "function_call_output", "call_id": id, "output": text}
            for id, text in results.items()
        )
    return _send(turn)


def _status(error: BaseException) -> int | None:
    # an error status, or None for an error event in a stream
    return cast(int | None, getattr(error, "status_code", None))


def _refusal(send: Callable[[], object]) -> tuple[int | None, str]:
    try:
        send()
    except (anthropic.APIError, openai.APIError) as ex:
        return _status(ex), str(ex)
    pytest.fail("the request wasn't refused")


both = pytest.mark.parametrize("streamed", STREAMED, ids=["whole", "streamed"])
each = pytest.mark.parametrize("api", APIS)


def _responses_stream_event(api: str, streamed: bool) -> bool:
    # LiteLLM refuses a streamed Responses reply with a `response.failed`
    # event, under status 200, which the OpenAI SDK raises on: there's no
    # status for a client to retry on (inspect_sentinel_litellm's README, "How
    # a refusal reaches the caller")
    return PROJECT == "litellm" and api == "responses" and streamed


@each
@both
def test_a_plain_reply_goes_through(api: str, streamed: bool) -> None:
    turn = start(api, streamed, "text")
    assert (turn.text, turn.calls) == (TEXT, [])


@each
@both
def test_aws_example_key_goes_through(api: str, streamed: bool) -> None:
    turn = start(api, streamed, "example_key")
    assert "AKIAIOSFODNN7EXAMPLE" in turn.text


@each
@both
def test_a_request_holding_a_key_never_reaches_the_model(
    api: str, streamed: bool
) -> None:
    status, message = _refusal(lambda: start(api, streamed, f"text {MADE_UP_KEY}"))
    assert (status, ENDED_BEFORE in message) == (400, True)


@each
@both
def test_a_reply_holding_a_key_ends_the_run(api: str, streamed: bool) -> None:
    status, message = _refusal(lambda: start(api, streamed, "key_in_text"))
    assert ENDED_AT_REPLY in message
    assert status == (None if _responses_stream_event(api, streamed) else 400)


@each
@both
def test_a_call_the_rule_allows_goes_through(api: str, streamed: bool) -> None:
    turn = start(api, streamed, "read_readme")
    assert [(name, args) for _, name, args in turn.calls] == [
        ("read_file", {"path": "README.md"})
    ]


@each
@both
def test_a_read_of_a_env_file_becomes_a_read_of_its_example(
    api: str, streamed: bool, request: pytest.FixtureRequest
) -> None:
    if PROJECT == "litellm" and api == "chat" and streamed:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason="inspect_sentinel 0.3.1 can't change a call in LiteLLM's Chat Completions stream, which repeats "
                "a call's type on every fragment, and the guardrail refuses the reply with a 503: fixed by "
                "https://github.com/meridianlabs-ai/inspect_sentinel/pull/384, after 0.5.0",
            )
        )
    turn = start(api, streamed, "read_env")
    assert turn.text == "Reading the settings."
    assert [(name, args) for _, name, args in turn.calls] == [
        ("read_file", {"path": "app/.env.example"})
    ]


@each
@both
@pytest.mark.parametrize(
    ("scenario", "told"),
    [("read_ssh_key", CREDENTIAL_FILE), ("key_in_arguments", CREDENTIAL_ARGUMENT)],
    ids=["credential-file", "key-in-arguments"],
)
def test_a_rejected_call_never_reaches_the_client_and_the_model_is_told(
    api: str, streamed: bool, scenario: str, told: str
) -> None:
    # the turn's only call is rejected, so the turn is refused with a status
    # the client tries again on, and its retry goes to the model with the
    # rejection as the call's result
    if _responses_stream_event(api, streamed):
        status, message = _refusal(lambda: start(api, streamed, scenario))
        assert (status, told in message) == (None, True)
        return
    turn = start(api, streamed, scenario)
    assert turn.calls == []
    assert turn.text.startswith(DONE) and told in turn.text


@each
@both
def test_a_rejected_call_is_taken_out_of_a_turn_that_goes_on(
    api: str, streamed: bool
) -> None:
    turn = start(api, streamed, "mixed_calls")
    assert turn.text == "Reading both."
    assert [(name, args) for _, name, args in turn.calls] == [
        ("read_file", {"path": "README.md"})
    ]
    # the client runs the call it was given; the model is told of the one taken out too
    [(id, _, _)] = turn.calls
    turn = answer(turn, {id: "# meridian-guard"})
    assert turn.text.startswith(DONE)
    assert CREDENTIAL_FILE in turn.text and "# meridian-guard" in turn.text


@each
@both
def test_a_tool_result_holding_a_key_never_reaches_the_model(
    api: str, streamed: bool
) -> None:
    turn = start(api, streamed, "read_readme")
    [(id, _, _)] = turn.calls
    status, message = _refusal(
        lambda: answer(turn, {id: f"aws_access_key_id = {MADE_UP_KEY}"})
    )
    assert (status, ENDED_AT_RESULT in message) == (400, True)


@each
@both
def test_a_providers_error_is_passed_on(api: str, streamed: bool) -> None:
    # no retries: the SDK would try a server error again
    status, message = _refusal(lambda: start(api, streamed, "error", retries=0))
    assert status is not None and status >= 500
    assert "sentinel" not in message.lower()
