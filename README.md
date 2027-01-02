# meridian-guard

The sentinel that Meridian's model proxies run: an
[inspect_sentinel](https://github.com/meridianlabs-ai/inspect_sentinel) rule,
the sidecar image it runs in, and the Compose projects that put the sidecar
beside a proxy (Envoy or LiteLLM). The proxies run this repository at an
exact commit, so a change here reaches them only when a server is moved to
that commit.

For now the rule is inspect_sentinel's `secrets_guard` example, renamed: it
keeps credentials (AWS access key IDs, GitHub tokens, private keys) away from
the model and the agent at all four stages. See `src/meridian_guard/__init__.py`.

## Layout

| Path | What |
|---|---|
| `src/meridian_guard/` | The rule. Its protocol is `meridian_guard/guard`, found through the package's `inspect_ai` entry point (`pyproject.toml`). |
| `tests/` | The rule's tests. |
| `sidecar/` | The sidecar image: `pyproject.toml` and `uv.lock` (inspect_sentinel at one commit of its repository, everything else locked by hash; the rule's test tools in a dev group the image leaves out) and `Dockerfile`, built from the repository's root. One image for both proxies. |
| `deploy/envoy/` | Envoy in front of the model providers, with the sidecar. Clients send their own provider keys. `envoy.yaml` is written by `write_envoy_yaml.py` there. |
| `deploy/litellm/` | LiteLLM in front of the model providers, with the sidecar, which LiteLLM's guardrail calls. LiteLLM holds the provider keys. |
| `deploy/check.sh` | An end-to-end check of a running project, through its proxy. |
| `ci/` | CI's stand-in for the model providers (`provider.py`), the overrides that put it behind each project (`compose.*.yaml`), the certificates it serves with (`certs.sh`), and the tests that talk to a project through its proxy (`test_proxy.py`). |

## Working on the rule

The tests, lint and type checks run in the sidecar's locked environment, so
they use the inspect_sentinel and inspect_ai the image runs:

```sh
uv sync --locked --project sidecar
uv run --locked --project sidecar pytest
uv run --locked --project sidecar ruff check .
uv run --locked --project sidecar ruff format --check .
uv run --locked --project sidecar pyright
```

A protocol's name is what `deploy/*/sentinel.yaml` uses, so keep
`meridian_guard/guard` as the one top-level protocol. When the rule grows,
`guard()` can combine several checks itself, and the deploy files don't change.

Nothing in this repository is secret. Anything written here is public, so the
rule holds no credentials and no internal names.

## Running a project locally

```sh
cd deploy/envoy && docker compose up -d --build --wait && cd ../..
deploy/check.sh envoy
ANTHROPIC_BASE_URL=http://localhost:8080 claude -p "say hi"   # with your own key

cd deploy/litellm && ANTHROPIC_API_KEY=... docker compose up -d --build --wait && cd ../..
deploy/check.sh litellm
```

`deploy/check.sh` needs no provider key. A request holding a made-up AWS
access key ID must be refused by the sentinel (a 400, before the model is
called), and one holding AWS's documented example key ID, which the rule
allows, must get past it to the provider. CI runs it for both projects.

Both projects listen on `127.0.0.1` only. A server merges an override of its
own over `compose.yaml` (where it listens, restarts, and for LiteLLM its keys
and its `litellm.yaml`).

## What the projects log

Each container writes to its own output, which a server ships to its log
system:

- **The sidecar:** the record log on standard output (`record_log: stdout` in
  `sentinel.yaml`): a line of JSON for each check the sentinel makes, each
  decision, and how each call ended, with the call's `exchange` id
  (inspect_sentinel's `docs/logging.qmd` describes the entries). Its own
  logging, uvicorn's access log among it, goes to standard error.
- **Envoy:** an access log on standard output, a line of JSON for each
  request, with the same `exchange` id for a request the sentinel was asked
  about. Its own logging, warnings only, goes to standard error.
- **LiteLLM:** its own logging. The guardrail puts the `exchange` id of each
  call it judges in LiteLLM's spend logs, as
  `spend_logs_metadata.inspect_sentinel_id`, where LiteLLM has a database.

None of them holds the requests or the replies. The record log holds the
rule's explanations, which name the kind of credential found and where, never
the credential itself (`src/meridian_guard/__init__.py`): keep it that way as
the rule grows.

## Checking replies: the stand-in provider

`deploy/check.sh` can't check what the sentinel does with the model's replies:
with no provider key, a request that gets past the sentinel gets an error from
the provider, never a reply for the sentinel to judge. So CI also runs each project in front of a stand-in for Anthropic's,
OpenAI's, ChatGPT's and Google's APIs (`ci/provider.py`). It answers with the replies a test asks
for: plain text, a reply holding a key, tool calls the rule lets through,
changes or rejects, and a provider's error. Then `ci/test_proxy.py` talks to the
proxy through the providers' own SDKs, in each API the proxy serves
(Anthropic's Messages, OpenAI's Chat Completions and Responses, plus Gemini and
ChatGPT Codex on Envoy), streamed and not, and checks what a client gets back,
retries included.

The stand-in answers to `api.anthropic.com` and `api.openai.com` (plus
`chatgpt.com` and `generativelanguage.googleapis.com` for Envoy) on the
project's network, with a certificate from a CA made for the run, which the
proxy is told to trust instead of its usual CAs. So each project runs with
its own configuration (`envoy.yaml`, `litellm.yaml`), unchanged.

```sh
ci/certs.sh
cd deploy/envoy && docker compose -f compose.yaml -f ../../ci/compose.envoy.yaml up -d --build --wait && cd ../..
MERIDIAN_GUARD_PROJECT=envoy uv run --locked --project sidecar pytest ci
```

The same with `litellm`. A test marked as an expected failure (`xfail`) is a
known fault of the inspect_sentinel the sidecar runs, with a link to its fix.
It's strict: once the fault is fixed, the test passes and CI fails until the
mark is taken out.

## Moving to a newer inspect_sentinel

A pull request does the first three steps below by itself. Every hour
`.github/workflows/sentinel-pr.yml` looks at the head of inspect_sentinel's
`main`, and when the sidecar isn't on it, opens "build: the sidecar on
inspect_sentinel at a commit of main (...)" from the branch
`build/inspect-sentinel`. There is only ever one: while it's open, a newer
commit rewrites it. Its description lists the inspect_sentinel commits it
brings and says when the record log's description changed. To get it at
once, or for a commit of `main` other than its head:

```sh
gh workflow run sentinel-pr.yml              # the head of inspect_sentinel's main
gh workflow run sentinel-pr.yml -f rev=<full SHA>
```

Steps 4 and 5 are yours, when CI on the pull request asks for them: push them
to the branch. From then on the workflow leaves the branch and the
description alone, and says so in its run; to hand the branch back, delete it.
Review and merge it as any other pull request. Nothing moves a proxy until a
server is moved to the merged commit.

These move together:

1. `sidecar/pyproject.toml`: the `inspect-sentinel` commit (`rev`, under
   `[tool.uv.sources]`), then `uv lock` in `sidecar/`. It's a commit, not a
   release, while no release has the server's health UI; the file says how to
   go back to a release.
2. `deploy/envoy/envoy.yaml`: written again with
   `uv run --locked --project sidecar python deploy/envoy/write_envoy_yaml.py`,
   never edited by hand. It's what inspect_sentinel's own
   `python -m inspect_sentinel.sidecar.envoy` writes, with an access log added;
   `tests/test_envoy_yaml.py` fails until it's written again.
3. `deploy/litellm/compose.yaml`: the LiteLLM guardrail's commit, the same
   one.
4. `deploy/*/sentinel.yaml`: any settings the release renames.
5. `ci/test_proxy.py`: the expected failures the release fixes, which CI
   points out.

The workflow has two jobs, because writing `envoy.yaml` runs the new
inspect_sentinel. The first makes the move with a token that can only read
and hands the result over as a patch. The second can push, and runs nothing:
it checks that the patch changes only the files of steps 1 to 3, that
`sidecar/pyproject.toml` and `deploy/litellm/compose.yaml` differ from `main`
only in the commit, and that the commit is in the history of inspect_sentinel's
`main`, then opens the pull request. It opens it as a GitHub App of its own,
whose key is in an environment only `main` may use, so the repository setting
that lets a workflow's token create and approve pull requests stays off.

Dependabot keeps the rest of `sidecar/uv.lock` moving. The images
(`sidecar/Dockerfile`, `deploy/*/compose.yaml`, `ci/compose.*.yaml`) are
pinned by digest and moved by hand.

## License

MIT. See `LICENSE`.
