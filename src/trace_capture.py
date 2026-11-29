"""
In-memory trace capture for OpenLLMetry spans.
Streamlit can import get_traces() to display LLM API call traces.
"""

import threading
from typing import List, Dict, Any
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry import trace

_trace_buffer: List[Dict[str, Any]] = []
_buffer_lock = threading.Lock()
_MAX_BUFFER_SIZE = 1000  # Maximum spans to retain (prevents memory leaks in long-running apps)


class InMemorySpanExporter(SpanExporter):
    """Custom exporter that stores spans in memory for Streamlit display."""
    def export(self, spans) -> SpanExportResult:
        with _buffer_lock:
            for span in spans:
                attrs = dict(span.attributes) if span.attributes else {}
                _trace_buffer.append({
                    "name": span.name,
                    "trace_id": format(span.context.trace_id, "032x"),
                    "span_id": format(span.context.span_id, "016x"),
                    "parent_span_id": format(span.parent.span_id, "016x") if span.parent and span.parent.span_id else None,
                    "start_time": span.start_time,
                    "end_time": span.end_time,
                    "duration_ms": (span.end_time - span.start_time) / 1_000_000 if span.end_time and span.start_time else None,
                    "attributes": attrs,
                    "llm_model": attrs.get("gen_ai.request.model") or attrs.get("llm.model"),
                    "llm_provider": attrs.get("gen_ai.system") or attrs.get("llm.provider"),
                    "input_tokens": attrs.get("gen_ai.usage.input_tokens") or attrs.get("llm.token_count.input"),
                    "output_tokens": attrs.get("gen_ai.usage.output_tokens") or attrs.get("llm.token_count.output"),
                    "total_tokens": attrs.get("gen_ai.usage.total_tokens") or attrs.get("llm.token_count.total"),
                    "events": [
                        {"name": e.name, "timestamp": e.timestamp, "attributes": dict(e.attributes) if e.attributes else {}}
                        for e in span.events
                    ] if span.events else [],
                    "status": str(span.status.status_code) if span.status else "UNSET",
                })
                # Trim buffer to prevent memory leaks in long-running applications
                if len(_trace_buffer) > _MAX_BUFFER_SIZE:
                    _trace_buffer[:] = _trace_buffer[-_MAX_BUFFER_SIZE:]
        return SpanExportResult.SUCCESS
    
    def shutdown(self) -> None:
        pass
    
    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


# Initialize tracer provider with in-memory exporter
# This must be called BEFORE openlit.init() in graph.py
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
trace.set_tracer_provider(_provider)


def get_traces() -> List[Dict[str, Any]]:
    """Get all captured traces for Streamlit display."""
    with _buffer_lock:
        return list(_trace_buffer)


def clear_traces() -> None:
    """Clear the trace buffer."""
    with _buffer_lock:
        _trace_buffer.clear()


def get_llm_spans() -> List[Dict[str, Any]]:
    """Filter traces to only LLM-related spans."""
    all_spans = get_traces()
    return [
        s for s in all_spans
        if s.get("llm_model") or s.get("llm_provider") or "llm" in s.get("name", "").lower() or "gen_ai" in s.get("name", "").lower()
    ]


def get_buffer_stats() -> Dict[str, Any]:
    """Get trace buffer statistics for monitoring."""
    with _buffer_lock:
        return {
            "current_size": len(_trace_buffer),
            "max_size": _MAX_BUFFER_SIZE,
            "usage_percent": round(len(_trace_buffer) / _MAX_BUFFER_SIZE * 100, 1) if _MAX_BUFFER_SIZE > 0 else 0,
        }


def set_max_buffer_size(size: int) -> None:
    """Configure maximum trace buffer size (minimum 100)."""
    global _MAX_BUFFER_SIZE
    _MAX_BUFFER_SIZE = max(100, size)
    # Trim if current buffer exceeds new limit
    with _buffer_lock:
        if len(_trace_buffer) > _MAX_BUFFER_SIZE:
            _trace_buffer[:] = _trace_buffer[-_MAX_BUFFER_SIZE:]