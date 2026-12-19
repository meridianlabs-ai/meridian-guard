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
| `sidecar/` | The sidecar image: `pyproject.toml` and `uv.lock` (inspect_sentinel at one release, everything locked by hash; the rule's test tools in a dev group the image leaves out) and `Dockerfile`, built from the repository's root. One image for both proxies. |
| `deploy/envoy/` | Envoy in front of the model providers, with the sidecar. Clients send their own provider keys. |
| `deploy/litellm/` | LiteLLM in front of the model providers, with the sidecar, which LiteLLM's guardrail calls. LiteLLM holds the provider keys. |
| `deploy/check.sh` | An end-to-end check of a running project, through its proxy. |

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

## Moving to a newer inspect_sentinel

These move together:

1. `sidecar/pyproject.toml`: the `inspect-sentinel` version, then `uv lock` in
   `sidecar/`.
2. `deploy/envoy/envoy.yaml`: written again with
   `uv run --project sidecar python -m inspect_sentinel.sidecar.envoy --sidecar-host sidecar`
   (keep the comment at its top), never edited by hand.
3. `deploy/litellm/compose.yaml`: the LiteLLM guardrail's commit, the
   matching release's tag.
4. `deploy/*/sentinel.yaml`: any settings the release renames.

Dependabot keeps the rest of `sidecar/uv.lock` moving. The images
(`sidecar/Dockerfile`, `deploy/*/compose.yaml`) are pinned by digest and
moved by hand.

## License

MIT. See `LICENSE`.
