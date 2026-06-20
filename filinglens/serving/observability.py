"""Arize Phoenix tracing for the RAG pipeline.

Every `llm.complete` call (generation, decomposition, LLM-judge) flows through the `anthropic`
SDK for both Anthropic and DeepSeek, so a single openinference `AnthropicInstrumentor` captures
all of them — prompts, completions, token counts, latency — with no per-call-site edits. We point an
OTEL tracer provider at a local Phoenix collector so traces are inspectable in one place during eval
and demos. Deps (arize-phoenix, openinference-instrumentation-anthropic) are imported lazily so the
core package never hard-depends on them.
"""

from __future__ import annotations

from typing import Any

_TRACER: Any | None = None  # set by setup_tracing(); used by trace_pipeline() for manual spans

# API surface assumed: arize-phoenix >= 4 (phoenix.otel.register, px.launch_app) and
# openinference-instrumentation-anthropic >= 0.1 (AnthropicInstrumentor.instrument).
_MISSING = (
    "Tracing deps missing. Install with:\n"
    "  uv pip install arize-phoenix openinference-instrumentation-anthropic"
)


def setup_tracing(project_name: str = "filinglens", *, launch_ui: bool = True) -> Any:
    """Start a local Phoenix collector and instrument the anthropic SDK. Returns the tracer.

    Idempotent: repeated calls reuse the existing tracer. `launch_ui=True` boots the local
    Phoenix app (UI + collector); set it False if a Phoenix server already runs elsewhere.
    """
    global _TRACER
    if _TRACER is not None:
        return _TRACER
    try:
        import phoenix as px
        from openinference.instrumentation.anthropic import AnthropicInstrumentor
        from phoenix.otel import register
    except ImportError as exc:  # pragma: no cover - depends on optional deps
        raise RuntimeError(_MISSING) from exc

    if launch_ui:
        px.launch_app()  # local UI + OTLP collector on the default port (http://localhost:6006)
    provider = register(project_name=project_name, auto_instrument=False)
    AnthropicInstrumentor().instrument(tracer_provider=provider)
    _TRACER = provider.get_tracer(__name__)
    return _TRACER


def trace_pipeline(question: str, variant: str = "hybrid", **kwargs: Any) -> dict:
    """Run pipeline.run_query in a manual span (retrieval + auto-traced LLM calls nest under it).

    AnthropicInstrumentor already captures every LLM call on its own; this span just groups a whole
    query (retrieval + generation) into one parent trace. Call setup_tracing() first.
    """
    from filinglens.rag import pipeline

    if _TRACER is None:
        return pipeline.run_query(question, variant=variant, **kwargs)
    with _TRACER.start_as_current_span("rag.run_query") as span:
        span.set_attribute("rag.question", question)
        span.set_attribute("rag.variant", variant)
        result = pipeline.run_query(question, variant=variant, **kwargs)
        span.set_attribute("rag.ranked_accessions", ",".join(result.get("ranked_accessions", [])))
        return result
