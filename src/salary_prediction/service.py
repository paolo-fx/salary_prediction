"""Observable local service; original prediction endpoints remain unchanged."""
from collections import Counter
import logging
from threading import Lock
from time import perf_counter

from fastapi import Request

from salary_prediction.api import app

_logger = logging.getLogger("uvicorn.error")
_lock = Lock()
_counts = Counter()
_elapsed = 0.0
_max_elapsed = 0.0


@app.middleware("http")
async def record_requests(request: Request, call_next):
    global _elapsed, _max_elapsed
    if request.url.path not in {"/health", "/predict"}:
        return await call_next(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        elapsed = (perf_counter() - start) * 1000
        with _lock:
            _counts[(request.url.path, status)] += 1
            _elapsed += elapsed
            _max_elapsed = max(_max_elapsed, elapsed)
        _logger.info("route=%s status=%s latency_ms=%.2f", request.url.path, status, elapsed)


@app.get("/metrics")
def metrics():
    """Process-local aggregate metrics, no prediction payloads or personal data."""
    with _lock:
        total = sum(_counts.values())
        return {
            "requests": total,
            "client_errors": sum(n for (_, s), n in _counts.items() if 400 <= s < 500),
            "server_errors": sum(n for (_, s), n in _counts.items() if s >= 500),
            "mean_latency_ms": round(_elapsed / total, 3) if total else 0,
            "max_latency_ms": round(_max_elapsed, 3),
            "by_route_status": [
                {"route": route, "status": status, "count": n}
                for (route, status), n in sorted(_counts.items())
            ],
            "scope": "single process; resets on restart",
        }
