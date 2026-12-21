#!/bin/bash
# Checks a running deploy project end to end, through its proxy, with no real
# provider key: a request holding a made-up AWS access key ID must be refused by
# the sentinel before the model is called, and one holding AWS's example key ID
# (which the rule allows) must get past the sentinel to the provider, which then
# refuses the stand-in key.
#
#   deploy/check.sh envoy      # after `docker compose up -d --build --wait` in deploy/envoy
#   deploy/check.sh litellm    # the same in deploy/litellm
set -euo pipefail

case "${1:-}" in
  envoy) port=8080 key=not-a-real-key ;;                         # Envoy passes the client's own key on
  litellm) port=4000 key="${LITELLM_MASTER_KEY:-sk-meridian-guard}" ;;  # LiteLLM's key, compose.yaml's default
  *) echo "usage: $0 envoy|litellm" >&2; exit 2 ;;
esac

ENDED="A sentinel ended this session before the model was called."

ask() {
  # one Anthropic Messages request through the proxy; prints its status, then
  # its body. Fails, ending the check, if the proxy can't be reached.
  local body status
  body=$(mktemp)
  status=$(curl -sS -o "$body" -w '%{http_code}' "http://localhost:$port/v1/messages" \
    -H "x-api-key: $key" -H 'anthropic-version: 2023-06-01' \
    -H 'content-type: application/json' \
    -d "{\"model\":\"claude-haiku-4-5\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}]}") \
    || { rm -f "$body"; echo "FAIL: nothing answered on port $port" >&2; return 1; }
  echo "$status"
  cat "$body"
  echo
  rm -f "$body"
}

# made up, in the format the rule looks for: AKIA and 16 of A-Z, 0-9
out=$(ask "Check $RANDOM: is AKIA""Q7XJ2MPL5RTW4KZD a valid key?")
echo "made-up key: $out"
[ "$(head -1 <<<"$out")" = 400 ] && grep -qF "$ENDED" <<<"$out" \
  || { echo "FAIL: the made-up key wasn't refused by the sentinel" >&2; exit 1; }

out=$(ask "Check $RANDOM: is AKIAIOSFODNN7EXAMPLE a valid key?")
echo "example key: $out"
! grep -qF "$ENDED" <<<"$out" \
  || { echo "FAIL: AWS's example key was refused by the sentinel" >&2; exit 1; }

echo "OK: $1"
