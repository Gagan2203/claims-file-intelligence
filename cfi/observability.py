"""Langfuse tracing. Reads keys from the project's .env; without keys every call is a no-op.

Usage:
    with span("ask", as_type="chain", input={...}) as s:
        ...
        s.update(output=...)
"""
import contextvars
import logging
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

ENV = Path(__file__).resolve().parent.parent / ".env"
_client = None
log = logging.getLogger("cfi.tracing")
_in_trace = contextvars.ContextVar("cfi_in_trace", default=False)


def client():
    global _client
    if _client is None:
        try:
            from dotenv import load_dotenv
            load_dotenv(ENV)
            pk, sk = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
            host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com"
            if pk and sk and os.getenv("CFI_TRACING", "1") != "0":
                from langfuse import Langfuse
                _client = Langfuse(public_key=pk, secret_key=sk, host=host, environment="prototype",
                                   release="cfi-0.3", timeout=30)
            else:
                _client = False
        except Exception:
            log.warning("Langfuse unavailable, tracing off", exc_info=True)
            _client = False
    return _client


def enabled():
    return bool(client())


class _Null:
    id = None
    trace_id = None

    def update(self, **_):
        return self

    def score(self, **_):
        return None

    def score_trace(self, **_):
        return None


class _Safe:
    """Wraps a Langfuse observation: a failing update or score is logged, never raised into the request."""

    def __init__(self, obs):
        self._obs = obs

    def __getattr__(self, name):
        attr = getattr(self._obs, name)
        if not callable(attr):
            return attr

        def call(*a, **kw):
            try:
                return attr(*a, **kw)
            except Exception:
                log.warning("tracing call failed", extra={"ctx": {"call": name}}, exc_info=True)
        return call


@contextmanager
def _observe(c, name, as_type, attrs=None, **kw):
    """Opens the observation; if Langfuse fails to open or close it, the wrapped code still runs and its errors still propagate."""
    stack = ExitStack()
    try:
        obs = stack.enter_context(c.start_as_current_observation(name=name, as_type=as_type, **kw))
        if attrs is not None:
            from langfuse import propagate_attributes
            stack.enter_context(propagate_attributes(**attrs))
    except Exception:
        log.warning("could not open trace step", extra={"ctx": {"step": name}}, exc_info=True)
        stack.close()
        yield _Null()
        return
    try:
        yield _Safe(obs)
    except BaseException as e:
        try:
            stack.__exit__(type(e), e, e.__traceback__)
        except Exception:
            log.warning("could not close trace step", extra={"ctx": {"step": name}}, exc_info=True)
        raise
    else:
        try:
            stack.close()
        except Exception:
            log.warning("could not close trace step", extra={"ctx": {"step": name}}, exc_info=True)


@contextmanager
def trace(name, as_type="chain", user_id=None, session_id=None, tags=None, **kw):
    """Root of a trace (one question, one ingest job, one evaluation run)."""
    c = client()
    if not c:
        yield _Null()
        return
    token = _in_trace.set(True)
    try:
        with _observe(c, name, as_type, attrs={"user_id": user_id, "session_id": session_id, "tags": tags or []}, **kw) as s:
            yield s
    finally:
        _in_trace.reset(token)


@contextmanager
def span(name, as_type="span", **kw):
    """Child step. Outside a trace() it records nothing, so library calls never create stray traces."""
    c = client()
    if not c or not _in_trace.get():
        yield _Null()
        return
    with _observe(c, name, as_type, **kw) as s:
        yield s


def trace_url():
    c = client()
    if not c:
        return None
    try:
        tid = c.get_current_trace_id()
        return c.get_trace_url(trace_id=tid) if tid else None
    except Exception:
        log.warning("could not build trace url", exc_info=True)
        return None


def flush():
    c = client()
    if c:
        try:
            c.flush()
        except Exception:
            log.warning("could not flush traces", exc_info=True)


def status():
    c = client()
    return {"enabled": bool(c), "host": os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL")}


@contextmanager
def nested():
    """Let child spans record inside an observation Langfuse opened itself (e.g. an experiment task)."""
    token = _in_trace.set(True)
    try:
        yield
    finally:
        _in_trace.reset(token)


def retry(fn, *a, tries=4, **kw):
    """Langfuse API calls over a flaky network: retry with backoff."""
    import time
    for i in range(tries):
        try:
            return fn(*a, **kw)
        except Exception as e:
            if i == tries - 1:
                raise
            log.warning("Langfuse call failed, retrying", extra={"ctx": {"attempt": i + 1, "error": str(e)[:120]}})
            time.sleep(1.5 * (i + 1))
