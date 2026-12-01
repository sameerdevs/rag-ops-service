"""OpenTelemetry setup.

Any OTLP/HTTP backend works: Langfuse, Arize Phoenix, Jaeger, Grafana Tempo.

- Langfuse: set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY (and LANGFUSE_HOST for the US
  region or self-hosting). The OTLP endpoint and Basic-auth header are derived automatically.
- Anything else: set RAGOPS_OTEL_EXPORTER_OTLP_ENDPOINT (+ optional ..._HEADERS).
"""

from __future__ import annotations

import base64

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from ragops.config import Settings

LANGFUSE_OTLP_PATH = "/api/public/otel/v1/traces"


def _parse_headers(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    pairs = (item.split("=", 1) for item in raw.split(",") if "=" in item)
    return {k.strip(): v.strip() for k, v in pairs}


def resolve_otlp_target(settings: Settings) -> tuple[str, dict[str, str]] | None:
    """Return (endpoint, headers) for the OTLP exporter, or None if tracing export is off."""
    if settings.otel_exporter_otlp_endpoint:
        return settings.otel_exporter_otlp_endpoint, _parse_headers(
            settings.otel_exporter_otlp_headers
        )
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        creds = f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode()
        token = base64.b64encode(creds).decode()
        endpoint = settings.langfuse_host.rstrip("/") + LANGFUSE_OTLP_PATH
        return endpoint, {"Authorization": f"Basic {token}"}
    return None


_provider: TracerProvider | None = None


def setup_tracing(settings: Settings) -> None:
    """Install the global tracer provider once per process (OTel forbids overriding it)."""
    global _provider
    if _provider is not None:
        return
    _provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name})
    )
    target = resolve_otlp_target(settings)
    if target:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint, headers = target
        _provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, headers=headers))
        )
    if settings.otel_console:
        _provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(_provider)


def flush_tracing() -> None:
    """Export buffered spans now (call on shutdown so short-lived runs don't lose traces)."""
    if _provider is not None:
        _provider.force_flush()
