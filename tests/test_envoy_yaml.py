"""deploy/envoy/envoy.yaml is what deploy/envoy/write_envoy_yaml.py writes, at the sidecar's inspect_sentinel."""

import importlib.util
from pathlib import Path

import yaml

SCRIPT = Path(__file__).parents[1] / "deploy" / "envoy" / "write_envoy_yaml.py"


def _render() -> str:
    spec = importlib.util.spec_from_file_location("write_envoy_yaml", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render()


def test_envoy_yaml_is_what_the_script_writes() -> None:
    assert (SCRIPT.parent / "envoy.yaml").read_text() == _render(), (
        "envoy.yaml is out of date: run "
        "`uv run --locked --project sidecar python deploy/envoy/write_envoy_yaml.py`"
    )


def test_the_access_log_has_the_exchange_and_no_credential() -> None:
    config = yaml.safe_load(_render())
    (listener,) = config["static_resources"]["listeners"]
    (manager,) = listener["filter_chains"][0]["filters"]
    settings = manager["typed_config"]
    # the shim can set the exchange id only in a namespace Envoy lets it
    receiving = settings["http_filters"][0]["typed_config"]["metadata_options"]
    assert receiving["receiving_namespaces"]["untyped"] == ["inspect_sentinel"]
    (log,) = settings["access_log"]
    fields = log["typed_config"]["log_format"]["json_format"]
    assert fields["exchange"] == "%DYNAMIC_METADATA(inspect_sentinel:exchange)%"
    # a client could put a key in the query string
    assert fields["path"] == "%PATH(NQ)%"
    written = " ".join(fields.values()).lower()
    for header in ("authorization", "x-api-key", "x-goog-api-key", "cookie"):
        assert header not in written
