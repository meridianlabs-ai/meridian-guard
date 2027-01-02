#!/bin/bash
# Makes a CA for one CI run and a certificate from it for api.anthropic.com,
# api.openai.com, chatgpt.com and generativelanguage.googleapis.com, which the
# stand-in provider (ci/provider.py) serves with, in ci/.certs/. The proxies
# are told to trust only that CA (ci/compose.*.yaml).
# Nothing here is kept: each run makes its own, and none is committed.
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)/.certs"
rm -rf "$dir" && mkdir -p "$dir" && cd "$dir"
# the extensions a real CA sets: Python's strict checks (3.13 and later) want
# them, where Envoy doesn't
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj "/CN=meridian-guard CI" \
  -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign" \
  -addext "subjectKeyIdentifier=hash" \
  -keyout ca.key -out ca.crt 2>/dev/null
openssl req -newkey rsa:2048 -nodes -subj "/CN=api.anthropic.com" \
  -keyout provider.key -out provider.csr 2>/dev/null
cat > ext.cnf <<'EXT'
subjectAltName=DNS:api.anthropic.com,DNS:api.openai.com,DNS:chatgpt.com,DNS:generativelanguage.googleapis.com
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
EXT
openssl x509 -req -in provider.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 1 \
  -extfile ext.cnf -out provider.crt 2>/dev/null
# readable by the containers' own users
chmod 644 ./*
echo "made ci/.certs/ (ca.crt, provider.crt, provider.key)"
