import base64

from ragops.config import Settings
from ragops.telemetry import resolve_otlp_target


def test_no_target_without_config():
    assert resolve_otlp_target(Settings(_env_file=None)) is None


def test_langfuse_keys_build_endpoint_and_basic_auth():
    s = Settings(
        _env_file=None,
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
        langfuse_host="https://cloud.langfuse.com/",
    )
    endpoint, headers = resolve_otlp_target(s)
    assert endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    decoded = base64.b64decode(headers["Authorization"].removeprefix("Basic ")).decode()
    assert decoded == "pk-lf-test:sk-lf-test"


def test_explicit_endpoint_wins_over_langfuse():
    s = Settings(
        _env_file=None,
        otel_exporter_otlp_endpoint="http://phoenix:6006/v1/traces",
        otel_exporter_otlp_headers="x-api-key=abc==",
        langfuse_public_key="pk",
        langfuse_secret_key="sk",
    )
    assert resolve_otlp_target(s) == ("http://phoenix:6006/v1/traces", {"x-api-key": "abc=="})
