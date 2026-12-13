"""Logging for the app and pipeline.

One call, setup(), configures the root logger:
  LOG_LEVEL   DEBUG / INFO (default) / WARNING / ERROR
  LOG_FORMAT  text (default, for a terminal) or json (one object per line, for log shippers)

Every record carries the current request id (set by the web middleware), so the lines
for one question can be pulled out of a busy log. Question text and claim content are
never logged at INFO; only ids, sizes, timings and outcomes.
"""
import contextvars
import json
import logging
import os
import sys
import time

request_id = contextvars.ContextVar("request_id", default="-")
_done = False


class _RequestId(logging.Filter):
    def filter(self, record):
        record.request_id = request_id.get()
        return True


class _Json(logging.Formatter):
    def format(self, record):
        out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
               "level": record.levelname, "logger": record.name, "request_id": getattr(record, "request_id", "-"),
               "msg": record.getMessage()}
        for k, v in getattr(record, "ctx", {}).items():
            out[k] = v
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


class _Text(logging.Formatter):
    def format(self, record):
        line = super().format(record)
        ctx = getattr(record, "ctx", None)
        return line + ("  " + " ".join(f"{k}={v}" for k, v in ctx.items()) if ctx else "")


def setup(level=None, fmt=None):
    """Idempotent: safe to call from the app, the CLI scripts and the tests."""
    global _done
    if _done:
        return
    level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    fmt = (fmt or os.getenv("LOG_FORMAT", "text")).lower()
    h = logging.StreamHandler(sys.stdout)
    h.addFilter(_RequestId())
    h.setFormatter(_Json() if fmt == "json" else
                   _Text("%(asctime)s %(levelname)-7s %(name)s [%(request_id)s] %(message)s", "%H:%M:%S"))
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(level)
    for noisy in ("httpx", "urllib3", "sentence_transformers", "transformers", "huggingface_hub", "opentelemetry", "langfuse"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _done = True


def get(name):
    return logging.getLogger(name)


def kv(**ctx):
    """Structured fields for one record: log.info("asked", extra=kv(claim=c, ms=12))."""
    return {"ctx": ctx}
