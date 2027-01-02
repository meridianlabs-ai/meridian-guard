# The sidecar: inspect_sentinel's sentinel server, with its Envoy shim, what it
# needs to read Anthropic's, OpenAI's and Google's traffic, and this
# repository's rule. One image for both proxies. Built from the repository's
# root (the deploy projects' compose.yaml give it as the context), and from
# nothing outside it.
FROM ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff AS uv

FROM python:3.13.18-slim@sha256:e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90

COPY --from=uv /uv /usr/local/bin/uv

# git, for uv: uv.lock has inspect_sentinel from its repository at one commit
# (sidecar/pyproject.toml), which uv fetches with it. Not git-lfs: nothing the
# sidecar installs is in Git LFS.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

# the image's own Python, and never one that uv downloads
ENV UV_PYTHON_DOWNLOADS=never
# where uv puts what it installs
ENV UV_PROJECT_ENVIRONMENT=/opt/sidecar

# The image keeps the repository's layout, since sidecar/pyproject.toml names
# the rule by the folder above it, "..".
WORKDIR /meridian-guard/sidecar

# Exactly the versions and hashes in uv.lock, without its dev group (the
# rule's test tools): uv resolves no versions here, and the build fails if
# uv.lock doesn't agree with pyproject.toml. First everything but the rule, so
# that a change to the rule doesn't install the rest again.
COPY sidecar/pyproject.toml sidecar/uv.lock ./
COPY pyproject.toml /meridian-guard/pyproject.toml
RUN uv sync --locked --no-dev --no-install-package meridian-guard

# the rule, which sentinel.yaml names as meridian_guard/guard
COPY src /meridian-guard/src
RUN uv sync --locked --no-dev
ENV PATH=/opt/sidecar/bin:$PATH

# 8900 for the sidecar's endpoints, 8902 for the Envoy shim (Envoy only)
EXPOSE 8900 8902
# the ports and the address are in sentinel.yaml's server stanza
ENTRYPOINT ["python", "-m", "inspect_sentinel.sidecar"]
