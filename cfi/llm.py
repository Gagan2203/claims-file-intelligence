"""Language models for the query layer, and the reranker.

Provider is picked automatically, first available wins:
  - NVIDIA hosted models (build.nvidia.com) when NVIDIA_API_KEY is in the project's .env
  - Google Gemini (gemini-3.5-flash-lite) when GEMINI_API_KEY is set
  - otherwise open models on this machine: qwen3:4b through Ollama, BAAI/bge-reranker-base
Responses are cached on disk (data/cache/llm_cache.json) so evaluation runs are repeatable
and do not re-spend calls.

Production note: the same models ship as self-hosted NIM containers, so claim text can stay
inside the insurer's US environment; the hosted trial API is for this prototype only.
"""
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

import requests

from . import logs

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache" / "llm_cache.json"
CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
RERANK_URL = "https://ai.api.nvidia.com/v1/retrieval/{model}/reranking"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_MODEL = os.getenv("CFI_GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_TIMEOUT = float(os.getenv("CFI_GEMINI_TIMEOUT", "30"))     # slower than this -> answer with the local model
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LOCAL_MODEL = os.getenv("CFI_LOCAL_LLM", "qwen3:4b")
MODELS = {
    "expand": os.getenv("CFI_EXPAND_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    "safety": os.getenv("CFI_SAFETY_MODEL", "nvidia/llama-3.1-nemotron-safety-guard-8b-v3"),
    "topic": os.getenv("CFI_TOPIC_MODEL", "nvidia/llama-3.1-nemoguard-8b-topic-control"),
    "rerank": os.getenv("CFI_RERANK_MODEL", "nvidia/nv-rerankqa-mistral-4b-v3"),
}
log = logs.get("cfi.llm")
_lock = threading.Lock()
_cache = None


def key():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    return os.getenv("NVIDIA_API_KEY")


def available():
    return bool(key())


_ollama = None


def local_available():
    global _ollama
    if _ollama is None:
        try:
            tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3).json()
            _ollama = any(m["name"] == LOCAL_MODEL for m in tags.get("models", []))
            if not _ollama:
                log.info("Ollama is running but the local model is missing", extra=logs.kv(model=LOCAL_MODEL))
        except (requests.RequestException, ValueError):
            _ollama = False
    return _ollama


def gemini_key():
    key()                     # loads .env
    return os.getenv("GEMINI_API_KEY")


def provider():
    forced = os.getenv("CFI_LLM")
    if forced == "off":                                                  # tests: rules only, no network
        return None
    if forced in ("nvidia", "gemini", "local"):                          # force one (evaluation, debugging)
        return forced
    return "nvidia" if available() else "gemini" if gemini_key() else "local" if local_available() else None


def _gemini_chat(payload):
    model = payload["model"]
    body = {k: v for k, v in payload.items() if k != "model"}
    r = requests.post(GEMINI_URL.format(model=model), json=body, timeout=GEMINI_TIMEOUT,
                      headers={"x-goog-api-key": gemini_key(), "content-type": "application/json"})
    if r.status_code == 429 or r.status_code >= 500:
        raise requests.HTTPError(f"{r.status_code}")
    r.raise_for_status()
    return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])


def _load():
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        except (OSError, ValueError):
            log.warning("LLM cache unreadable, starting empty", exc_info=True)
            _cache = {}
    return _cache


def _cached(payload, call):
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    with _lock:
        hit = _load().get(h)
    if hit is not None:
        return hit, True
    res = call()
    if res is not None:
        with _lock:
            _load()[h] = res
            try:
                CACHE.parent.mkdir(parents=True, exist_ok=True)
                tmp = CACHE.with_suffix(".tmp")
                tmp.write_text(json.dumps(_cache))
                tmp.replace(CACHE)                        # atomic: a crash never leaves half a file
            except OSError:
                log.warning("could not write LLM cache", exc_info=True)
    return res, False


def _post(url, payload, timeout=60, tries=3):
    for n in range(tries):
        try:
            r = requests.post(url, json=payload, timeout=timeout,
                              headers={"Authorization": f"Bearer {key()}", "Accept": "application/json"})
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception:
            if n == tries - 1:
                raise
            time.sleep(1.5 * (n + 1))


def _ollama_chat(payload):
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["message"]["content"]


def chat(role, messages, max_tokens=400, local_messages=None, prov=None, **extra):
    """Returns (text, meta) or (None, meta). meta: model, provider, ms, cached, error.
    local_messages: a prompt for the local model when the NVIDIA prompt format is model-specific."""
    prov = prov or provider()
    model = MODELS[role] if prov == "nvidia" else GEMINI_MODEL if prov == "gemini" else LOCAL_MODEL
    meta = {"model": model, "provider": prov, "ms": 0, "cached": False}
    if not prov:
        meta["error"] = "no model available (set NVIDIA_API_KEY or start Ollama)"
        return None, meta
    if prov == "nvidia":
        payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, **extra}
        call = lambda: _post(CHAT_URL, payload)["choices"][0]["message"]["content"]
    elif prov == "gemini":
        msgs = local_messages or messages
        payload = {"model": model,
                   "contents": [{"role": "user", "parts": [{"text": m["content"]}]} for m in msgs if m["role"] != "system"],
                   "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": max_tokens}}
        system = [m["content"] for m in msgs if m["role"] == "system"]
        if system:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system)}]}
        call = lambda: _gemini_chat(payload)
    else:
        payload = {"model": model, "messages": local_messages or messages, "stream": False, "think": False, "format": "json",
                   "keep_alive": "30m", "options": {"temperature": 0, "num_predict": max_tokens, "seed": 7}}
        call = lambda: _ollama_chat(payload)
    t0 = time.perf_counter()
    try:
        res, meta["cached"] = _cached(payload, call)
    except Exception as e:
        meta["error"] = str(e)[:200]
        res = None
        log.warning("LLM call failed", extra=logs.kv(provider=prov, model=model, role=role, error=meta["error"]))
    meta["ms"] = round((time.perf_counter() - t0) * 1000)
    log.debug("LLM call", extra=logs.kv(provider=prov, model=model, role=role, ms=meta["ms"], cached=meta["cached"]))
    if res is None and prov == "gemini" and local_available():
        local, lmeta = chat(role, messages, max_tokens, local_messages, prov="local")
        if local is not None:
            lmeta.update(fallback=True, error=f"Gemini: {meta.get('error')}", ms=meta["ms"] + lmeta["ms"])
            return local, lmeta
    if res:
        res = re.sub(r"<think>.*?</think>", "", res, flags=re.S).strip()
    return res, meta


def rerank(query, passages):
    """NVIDIA hosted reranker. Scores for each passage (higher = more relevant), or (None, meta) without a key."""
    model = MODELS["rerank"]
    meta = {"model": model, "ms": 0, "cached": False}
    if not available() or not passages:
        meta["error"] = "NVIDIA_API_KEY not set" if passages else "no passages"
        return None, meta
    payload = {"model": model, "query": {"text": query}, "passages": [{"text": p[:2000]} for p in passages],
               "truncate": "END"}
    t0 = time.perf_counter()
    try:
        res, meta["cached"] = _cached(payload, lambda: _post(RERANK_URL.format(model=model), payload)["rankings"])
    except Exception as e:
        meta["error"] = str(e)[:200]
        res = None
        log.warning("rerank call failed", extra=logs.kv(model=model, error=meta["error"]))
    meta["ms"] = round((time.perf_counter() - t0) * 1000)
    if res is None:
        return None, meta
    scores = [0.0] * len(passages)
    for r in res:
        scores[r["index"]] = float(r["logit"])
    return scores, meta


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        log.debug("model returned invalid JSON", extra=logs.kv(text=(text or "")[:120]))
        return None
