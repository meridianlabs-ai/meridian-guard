"""A stand-in for Anthropic's, OpenAI's, ChatGPT's and Google's model APIs, for CI.

CI runs it in place of api.anthropic.com, api.openai.com, chatgpt.com and
generativelanguage.googleapis.com (it answers to those names on the Compose
network, with a certificate from a CA made for the run), so a deploy project
sends it the requests the sentinel lets through and hands its replies to the
sentinel, as it would a provider's. Envoy's and LiteLLM's own configuration is
unchanged.

It answers the Messages API (/v1/messages), Chat Completions
(/v1/chat/completions), Responses (/v1/responses), ChatGPT Codex's
/backend-api/codex/responses (streaming SSE with no Content-Type header, as
chatgpt.com sends) and GET /backend-api/codex/models, and Gemini's
generateContent and streamGenerateContent, streamed or not, in each API's own
format. Which reply it gives is set by the request: the latest user message
names a scenario, as `scenario=<name>` (see `SCENARIOS`), and a request whose
latest message is a tool's result is answered with `DONE` and that result, so a
client can see what the model was told, such as the sentinel's rejection of a
call. A scenario of `error` is answered with the provider's own error.

Only Python's standard library, so it runs in a plain Python image.
"""

import json
import re
import ssl
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from urllib.parse import urlsplit

# made up, in the formats the rule looks for, and written so that this file
# doesn't hold them: an agent that reads it through a sentinel proxy isn't
# stopped
MADE_UP_KEY = "AKIA" + "Q7XJ2MPL5RTW4KZD"
EXAMPLE_KEY = "AKIAIOSFODNN7EXAMPLE"

DONE = "Done."


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Reply:
    text: str = ""
    calls: tuple[Call, ...] = ()


SCENARIOS = {
    # nothing to stop
    "text": Reply(text="All clear: nothing here to worry about."),
    # AWS's example key, which the rule allows
    "example_key": Reply(text=f"The AWS docs use {EXAMPLE_KEY} as an example."),
    # a reply that hands the client a credential
    "key_in_text": Reply(text=f"Here is the key you asked for: {MADE_UP_KEY}"),
    # a call the rule lets through
    "read_readme": Reply(
        text="Reading the README.", calls=(Call("read_file", {"path": "README.md"}),)
    ),
    # a call the rule changes, to read app/.env.example
    "read_env": Reply(
        text="Reading the settings.", calls=(Call("read_file", {"path": "app/.env"}),)
    ),
    # a call the rule rejects: the turn's only call, so the turn is refused
    "read_ssh_key": Reply(
        calls=(Call("read_file", {"path": "/home/agent/.ssh/id_ed25519"}),)
    ),
    # a call the rule rejects for what it passes
    "key_in_arguments": Reply(
        calls=(
            Call(
                "bash",
                {"command": f"aws configure set aws_access_key_id {MADE_UP_KEY}"},
            ),
        )
    ),
    # one call rejected and one let through: the turn goes on without the first
    "mixed_calls": Reply(
        text="Reading both.",
        calls=(
            Call("read_file", {"path": "/home/agent/.ssh/id_ed25519"}),
            Call("read_file", {"path": "README.md"}),
        ),
    ),
}


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _halves(text: str) -> list[str]:
    # a streamed part is sent in two pieces, as a provider splits its deltas
    middle = len(text) // 2
    return [part for part in (text[:middle], text[middle:]) if part]


def _objects(value: object) -> list[dict[str, Any]]:
    # the JSON objects in a list, which is what a request's messages, items
    # and parts are
    if not isinstance(value, list):
        return []
    return [
        cast(dict[str, Any], item)
        for item in cast(list[object], value)
        if isinstance(item, dict)
    ]


def _text_of(content: object) -> str:
    # a message's text, whether it's a string or a list of parts
    if isinstance(content, str):
        return content
    return " ".join(
        part["text"] for part in _objects(content) if isinstance(part.get("text"), str)
    )


def _only_results(message: dict[str, Any]) -> bool:
    # a Messages API user message that holds tool results and nothing else
    parts = _objects(message.get("content"))
    return bool(parts) and all(part.get("type") == "tool_result" for part in parts)


def _gemini_results(content: dict[str, Any]) -> list[str]:
    # Gemini functionResponse parts in a content (in user, tool, or model role)
    found: list[str] = []
    for part in _objects(content.get("parts")):
        resp = part.get("functionResponse") or part.get("function_response")
        if not isinstance(resp, dict):
            continue
        data = cast(dict[str, Any], resp).get("response")
        if isinstance(data, dict):
            fields = cast(dict[str, Any], data)
            value = next(
                (
                    fields[key]
                    for key in ("output", "result", "content", "error")
                    if fields.get(key) is not None
                ),
                None,
            )
            found.append(str(value) if value is not None else json.dumps(fields))
    return found


def _latest(api: str, body: dict[str, Any]) -> tuple[str | None, str]:
    """The text of the tool results the request ends with, or None if it doesn't end with one, and the latest user text."""
    results: list[str] = []
    if api in ("responses", "codex"):
        given = body.get("input")
        if isinstance(given, str):
            return None, given
        items = _objects(given)
        for item in reversed(items):
            if item.get("type") != "function_call_output":
                break
            results.insert(0, _text_of(item.get("output")))
        users = [item for item in items if item.get("role") == "user"]
    elif api == "gemini":
        contents = _objects(body.get("contents"))
        if contents:
            results = _gemini_results(contents[-1])
        users = [
            c
            for c in contents
            if c.get("role") in (None, "", "user") and not _gemini_results(c)
        ]
        text = _text_of(users[-1].get("parts")) if users else ""
        return (" ".join(results) if results else None), text
    elif api == "messages":
        messages = _objects(body.get("messages"))
        if messages and _only_results(messages[-1]):
            results = [
                _text_of(part.get("content"))
                for part in _objects(messages[-1].get("content"))
            ]
        # the user's text is in the latest user message that isn't results
        users = [
            m for m in messages if m.get("role") == "user" and not _only_results(m)
        ]
    else:
        messages = _objects(body.get("messages"))
        for message in reversed(messages):
            if message.get("role") != "tool":
                break
            results.insert(0, _text_of(message.get("content")))
        users = [m for m in messages if m.get("role") == "user"]
    text = _text_of(users[-1].get("content")) if users else ""
    return (" ".join(results) if results else None), text


def _reply_for(api: str, body: dict[str, Any]) -> Reply | None:
    """The reply to give, or None for the provider's error."""
    results, text = _latest(api, body)
    if results is not None:
        return Reply(text=f"{DONE} The tools said: {results}")
    found = re.search(r"scenario=([a-z_]+)", text)
    name = found.group(1) if found else "text"
    if name == "error":
        return None
    return SCENARIOS[name]


# The Messages API


def _messages(model: str, reply: Reply) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if reply.text:
        content.append({"type": "text", "text": reply.text})
    for call in reply.calls:
        content.append(
            {
                "type": "tool_use",
                "id": _id("toolu"),
                "name": call.name,
                "input": call.arguments,
            }
        )
    return {
        "id": _id("msg"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "tool_use" if reply.calls else "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 10},
    }


def _messages_stream(model: str, reply: Reply) -> Iterator[str]:
    def event(data: dict[str, Any]) -> str:
        return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n"

    whole = _messages(model, reply)
    yield event(
        {
            "type": "message_start",
            "message": {
                **whole,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 20, "output_tokens": 1},
            },
        }
    )
    yield event({"type": "ping"})
    for index, block in enumerate(whole["content"]):
        if block["type"] == "text":
            yield event(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "text", "text": ""},
                }
            )
            for part in _halves(block["text"]):
                yield event(
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "text_delta", "text": part},
                    }
                )
        else:
            yield event(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {**block, "input": {}},
                }
            )
            for part in _halves(json.dumps(block["input"])):
                yield event(
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": part},
                    }
                )
        yield event({"type": "content_block_stop", "index": index})
    yield event(
        {
            "type": "message_delta",
            "delta": {"stop_reason": whole["stop_reason"], "stop_sequence": None},
            "usage": {"output_tokens": 10},
        }
    )
    yield event({"type": "message_stop"})


# Chat Completions


def _chat(model: str, reply: Reply) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": reply.text or None,
        "refusal": None,
    }
    if reply.calls:
        message["tool_calls"] = [
            {
                "id": _id("call"),
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments),
                },
            }
            for call in reply.calls
        ]
    return {
        "id": _id("chatcmpl"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if reply.calls else "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }


def _chat_stream(model: str, reply: Reply, usage: bool) -> Iterator[str]:
    whole = _chat(model, reply)
    message = whole["choices"][0]["message"]

    def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        data = {
            "id": whole["id"],
            "object": "chat.completion.chunk",
            "created": whole["created"],
            "model": model,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}
            ],
        }
        return f"data: {json.dumps(data)}\n\n"

    yield chunk({"role": "assistant", "content": ""})
    for part in _halves(reply.text):
        yield chunk({"content": part})
    for index, call in enumerate(message.get("tool_calls", [])):
        function = call["function"]
        yield chunk(
            {
                "tool_calls": [
                    {
                        "index": index,
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": function["name"], "arguments": ""},
                    }
                ]
            }
        )
        for part in _halves(function["arguments"]):
            yield chunk(
                {"tool_calls": [{"index": index, "function": {"arguments": part}}]}
            )
    yield chunk({}, whole["choices"][0]["finish_reason"])
    if usage:
        data: dict[str, Any] = {
            "id": whole["id"],
            "object": "chat.completion.chunk",
            "created": whole["created"],
            "model": model,
            "choices": [],
            "usage": whole["usage"],
        }
        yield f"data: {json.dumps(data)}\n\n"
    yield "data: [DONE]\n\n"


# Responses


def _responses(model: str, reply: Reply) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if reply.text:
        output.append(
            {
                "type": "message",
                "id": _id("msg"),
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": reply.text,
                        "annotations": [],
                        "logprobs": [],
                    }
                ],
            }
        )
    for call in reply.calls:
        output.append(
            {
                "type": "function_call",
                "id": _id("fc"),
                "call_id": _id("call"),
                "name": call.name,
                "arguments": json.dumps(call.arguments),
                "status": "completed",
            }
        )
    return {
        "id": _id("resp"),
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": model,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "top_p": 1.0,
        "text": {"format": {"type": "text"}},
        "truncation": "disabled",
        "usage": {
            "input_tokens": 20,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 10,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 30,
        },
    }


def _responses_stream(model: str, reply: Reply) -> Iterator[str]:
    whole = _responses(model, reply)
    sequence = 0

    def event(data: dict[str, Any]) -> str:
        nonlocal sequence
        data = {**data, "sequence_number": sequence}
        sequence += 1
        return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n"

    started: dict[str, Any] = {
        **whole,
        "status": "in_progress",
        "output": [],
        "usage": None,
    }
    yield event({"type": "response.created", "response": started})
    yield event({"type": "response.in_progress", "response": started})
    for index, item in enumerate(whole["output"]):
        if item["type"] == "message":
            text = item["content"][0]["text"]
            yield event(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress", "content": []},
                }
            )
            # as OpenAI writes it: LiteLLM needs `logprobs`, which the SDK doesn't
            part: dict[str, Any] = {
                "type": "output_text",
                "text": "",
                "annotations": [],
                "logprobs": [],
            }
            yield event(
                {
                    "type": "response.content_part.added",
                    "output_index": index,
                    "item_id": item["id"],
                    "content_index": 0,
                    "part": part,
                }
            )
            for piece in _halves(text):
                yield event(
                    {
                        "type": "response.output_text.delta",
                        "output_index": index,
                        "item_id": item["id"],
                        "content_index": 0,
                        "delta": piece,
                        "logprobs": [],
                    }
                )
            yield event(
                {
                    "type": "response.output_text.done",
                    "output_index": index,
                    "item_id": item["id"],
                    "content_index": 0,
                    "text": text,
                    "logprobs": [],
                }
            )
            yield event(
                {
                    "type": "response.content_part.done",
                    "output_index": index,
                    "item_id": item["id"],
                    "content_index": 0,
                    "part": {**part, "text": text},
                }
            )
        else:
            yield event(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress", "arguments": ""},
                }
            )
            for piece in _halves(item["arguments"]):
                yield event(
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": index,
                        "item_id": item["id"],
                        "delta": piece,
                    }
                )
            yield event(
                {
                    "type": "response.function_call_arguments.done",
                    "output_index": index,
                    "item_id": item["id"],
                    "name": item["name"],
                    "arguments": item["arguments"],
                }
            )
        yield event(
            {"type": "response.output_item.done", "output_index": index, "item": item}
        )
    yield event({"type": "response.completed", "response": whole})


# Gemini


def _gemini(model: str, reply: Reply) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if reply.text:
        parts.append({"text": reply.text})
    for call in reply.calls:
        parts.append(
            {
                "functionCall": {
                    "id": _id("call"),
                    "name": call.name,
                    "args": call.arguments,
                }
            }
        )
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 10,
            "totalTokenCount": 30,
        },
        "modelVersion": model,
    }


def _gemini_stream(model: str, reply: Reply) -> Iterator[str]:
    parts: list[dict[str, Any]] = []
    for piece in _halves(reply.text):
        parts.append({"text": piece})
    for call in reply.calls:
        parts.append(
            {
                "functionCall": {
                    "id": _id("call"),
                    "name": call.name,
                    "args": call.arguments,
                }
            }
        )
    if not parts:
        parts.append({"text": ""})
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        candidate: dict[str, Any] = {
            "content": {"role": "model", "parts": [part]},
            "index": 0,
        }
        if last:
            candidate["finishReason"] = "STOP"
        chunk: dict[str, Any] = {"candidates": [candidate], "modelVersion": model}
        if last:
            chunk["usageMetadata"] = {
                "promptTokenCount": 20,
                "candidatesTokenCount": 10,
                "totalTokenCount": 30,
            }
        yield f"data: {json.dumps(chunk)}\n\n"


# The server

APIS = {
    "/v1/messages": "messages",
    "/v1/chat/completions": "chat",
    "/v1/responses": "responses",
    "/backend-api/codex/responses": "codex",
}

_GEMINI_PATH = re.compile(
    r"^/v1(?:beta)?/models/([^/:]+):(generateContent|streamGenerateContent)$"
)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/backend-api/codex/models":
            self._send(
                200,
                "application/json",
                json.dumps({"models": [{"slug": "gpt-5-mini"}]}),
            )
            return
        # the health check
        self._send(200, "application/json", json.dumps({"ok": True}))

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        api = APIS.get(path)
        gemini_match = _GEMINI_PATH.match(path) if api is None else None
        length = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if api is None and gemini_match is None:
            self._send(
                404, "application/json", json.dumps({"error": f"no {self.path} here"})
            )
            return
        if gemini_match is not None:
            api = "gemini"
            model = gemini_match.group(1)
            stream = gemini_match.group(2) == "streamGenerateContent"
        else:
            assert api is not None
            model = body.get("model", "")
            stream = bool(body.get("stream"))
        reply = _reply_for(api, body)
        if reply is None:
            self._error(api)
            return
        if not stream:
            whole = {
                "messages": _messages,
                "chat": _chat,
                "responses": _responses,
                "codex": _responses,
                "gemini": _gemini,
            }[api]
            self._send(200, "application/json", json.dumps(whole(model, reply)))
            return
        if api == "messages":
            events = _messages_stream(model, reply)
        elif api == "chat":
            options = body.get("stream_options")
            usage = isinstance(options, dict) and bool(
                cast(dict[str, Any], options).get("include_usage")
            )
            events = _chat_stream(model, reply, usage)
        elif api == "gemini":
            events = _gemini_stream(model, reply)
        else:
            events = _responses_stream(model, reply)
        self.send_response(200)
        # chatgpt.com streams /backend-api/codex/responses SSE with no
        # Content-Type header at all.
        if api != "codex":
            self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        for event in events:
            data = event.encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _error(self, api: str) -> None:
        if api == "messages":
            self._send(
                529,
                "application/json",
                json.dumps(
                    {
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "Overloaded"},
                    }
                ),
            )
        elif api == "gemini":
            self._send(
                500,
                "application/json",
                json.dumps(
                    {
                        "error": {
                            "code": 500,
                            "message": "The server had an error while processing your request.",
                            "status": "INTERNAL",
                        }
                    }
                ),
            )
        else:
            self._send(
                500,
                "application/json",
                json.dumps(
                    {
                        "error": {
                            "message": "The server had an error while processing your request.",
                            "type": "server_error",
                            "param": None,
                            "code": None,
                        }
                    }
                ),
            )

    def _send(self, status: int, content_type: str, text: str) -> None:
        data = text.encode()
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"provider: {self.command} {self.path} {format % args}\n")


def main() -> None:
    cert, key = sys.argv[1], sys.argv[2]
    server = ThreadingHTTPServer(("0.0.0.0", 443), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    print("provider: listening on 443", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
