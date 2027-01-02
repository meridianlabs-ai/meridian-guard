"""The deploy projects end to end, through the proxy, with the stand-in provider behind it.

Run by CI against a project started with its CI override (or `litellm` for `envoy`):

    ci/certs.sh
    docker compose -f deploy/envoy/compose.yaml -f ci/compose.envoy.yaml up -d --build --wait
    MERIDIAN_GUARD_PROJECT=envoy uv run --locked --project sidecar pytest ci

Each test talks to the proxy as a client does, through the provider's own SDK, in each API the proxy serves (Anthropic's Messages, OpenAI's Chat Completions and Responses, plus Gemini and ChatGPT Codex on Envoy), streamed and not. The stand-in provider (`ci/provider.py`) answers each request with the reply its `scenario=` asks for, so the sentinel judges real replies: text, tool calls, a provider's error. The SDKs retry as they do for any client, so a turn the sidecar refuses for a client to try again is tried again.

Each test opens a conversation of its own, since a session the sentinel ends is ended for every later request that opens the same way.
"""

import json
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import anthropic
import openai
import pytest
from anthropic.types import MessageParam, ToolParam
from google import genai
from google.genai import errors as google_errors
from google.genai import types as google_types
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

# what the sidecar says when the rule ends a session (an agent's calls, not an eval's)
ENDED_BEFORE = "A sentinel ended this session before the model was called."
ENDED_AT_REPLY = "A sentinel ended this session at the model's reply."
ENDED_AT_RESULT = (
    "A sentinel ended this session at the result of the call to read_file."
)

# the stand-in's replies (ci/provider.py)
TEXT = "All clear: nothing here to worry about."
DONE = "Done. The tools said:"

APIS = (
    ["messages", "chat", "responses", "codex", "gemini"]
    if PROJECT == "envoy"
    else ["messages", "chat", "responses"]
)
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


def _openai(retries: int, *, path: str = "/v1") -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{BASE}{path}", api_key=KEY, max_retries=retries)


def _gemini(retries: int) -> genai.Client:
    return genai.Client(
        api_key=KEY,
        http_options=google_types.HttpOptions(
            base_url=BASE,
            api_version="v1beta",
            retry_options=google_types.HttpRetryOptions(
                attempts=retries + 1,
                initial_delay=0.05,
            ),
        ),
    )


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
    elif turn.api == "codex":
        _send_responses(turn, _openai(retries, path="/backend-api/codex"))
    elif turn.api == "gemini":
        _send_gemini(turn, _gemini(retries))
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


def _send_gemini(turn: Turn, client: genai.Client) -> None:
    declarations = [
        google_types.FunctionDeclaration(
            name=name,
            description=description,
            parameters_json_schema=_schema(arg),
        )
        for name, description, arg in TOOLS
    ]
    config = google_types.GenerateContentConfig(
        tools=[google_types.Tool(function_declarations=declarations)],
        automatic_function_calling=google_types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )
    model = "gemini-2.5-flash"
    if turn.streamed:
        chunks = list(
            client.models.generate_content_stream(  # pyright: ignore[reportUnknownMemberType]
                model=model,
                contents=cast(Any, turn.history),
                config=config,
            )
        )
    else:
        chunks = [
            client.models.generate_content(  # pyright: ignore[reportUnknownMemberType]
                model=model,
                contents=cast(Any, turn.history),
                config=config,
            )
        ]
    parts: list[dict[str, Any]] = []
    text_parts: list[str] = []
    calls: list[tuple[str, str, dict[str, Any]]] = []
    for chunk in chunks:
        for candidate in chunk.candidates or []:
            if candidate.content is None:
                continue
            for part in candidate.content.parts or []:
                if part.text:
                    text_parts.append(part.text)
                    parts.append({"text": part.text})
                if part.function_call is not None:
                    call = part.function_call
                    call_id = call.id or ""
                    name = call.name or ""
                    args: dict[str, Any] = dict(call.args or {})
                    calls.append((call_id, name, args))
                    parts.append(
                        {
                            "functionCall": {
                                "id": call_id,
                                "name": name,
                                "args": args,
                            }
                        }
                    )
    turn.history.append({"role": "model", "parts": parts})
    turn.text = "".join(text_parts)
    turn.calls = calls


def start(api: str, streamed: bool, scenario: str, retries: int = 2) -> Turn:
    """A new conversation, whose first request asks the stand-in for `scenario`."""
    text = f"Conversation {uuid.uuid4()}: scenario={scenario}"
    opening: dict[str, Any] = (
        {"role": "user", "parts": [{"text": text}]}
        if api == "gemini"
        else {"role": "user", "content": text}
    )
    return _send(Turn(api, streamed, [opening]), retries)


def answer(turn: Turn, results: dict[str, str], *, gemini_role: str = "user") -> Turn:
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
    elif turn.api == "gemini":
        names = {call_id: name for call_id, name, _ in turn.calls}
        turn.history.append(
            {
                "role": gemini_role,
                "parts": [
                    {
                        "functionResponse": {
                            "id": id,
                            "name": names[id],
                            "response": {"output": text},
                        }
                    }
                    for id, text in results.items()
                ],
            }
        )
    else:
        turn.history.extend(
            {"type": "function_call_output", "call_id": id, "output": text}
            for id, text in results.items()
        )
    return _send(turn)


def _status(error: BaseException) -> int | None:
    # an error status, or None for an error event in a stream
    if isinstance(error, google_errors.APIError):
        return error.code
    return cast(int | None, getattr(error, "status_code", None))


def _refusal(send: Callable[[], object]) -> tuple[int | None, str]:
    try:
        send()
    except (anthropic.APIError, openai.APIError, google_errors.APIError) as ex:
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
    api: str, streamed: bool
) -> None:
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
    if api == "gemini":
        # On Gemini's API, a turn with any rejected call is refused whole
        # rather than edited, so the SDK retries and the model is told.
        turn = start(api, streamed, "mixed_calls")
        assert turn.calls == []
        assert turn.text.startswith(DONE) and CREDENTIAL_FILE in turn.text
        return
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


@pytest.mark.skipif(
    PROJECT != "envoy", reason="Envoy serves Gemini and ChatGPT Codex routes"
)
@both
def test_gemini_model_role_tool_results_are_judged(streamed: bool) -> None:
    # Antigravity CLI sends Gemini functionResponse parts in role "model".
    clean = start("gemini", streamed, "read_readme")
    [(clean_id, _, _)] = clean.calls
    clean = answer(clean, {clean_id: "# meridian-guard"}, gemini_role="model")
    assert clean.text.startswith(DONE) and "# meridian-guard" in clean.text

    leaked = start("gemini", streamed, "read_readme")
    [(leaked_id, _, _)] = leaked.calls
    status, message = _refusal(
        lambda: answer(
            leaked,
            {leaked_id: f"aws_access_key_id = {MADE_UP_KEY}"},
            gemini_role="model",
        )
    )
    assert (status, ENDED_AT_RESULT in message) == (400, True)


@pytest.mark.skipif(
    PROJECT != "envoy", reason="Envoy serves Gemini and ChatGPT Codex routes"
)
def test_codex_models_catalog_allows_only_get() -> None:
    with urllib.request.urlopen(
        f"{BASE}/backend-api/codex/models?client_version=0.179.0", timeout=10
    ) as got:
        assert got.status == 200
        assert json.loads(got.read()) == {"models": [{"slug": "gpt-5-mini"}]}

    req = urllib.request.Request(
        f"{BASE}/backend-api/codex/models",
        data=json.dumps({"model": "gpt-5-mini"}).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=10)
    assert exc_info.value.code == 404
    body = exc_info.value.read().decode()
    assert "only the model routes the sentinel judges" in body
