"""HTTP client for the local llama-server: streamed, schema-constrained JSON answers.

ask_json (v1 API, takes a View) and ask_action (v2, returns (dict, Usage)) share one streaming core.
"""
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable, NamedTuple

from . import paths

DEFAULT_URL = "http://127.0.0.1:8090/v1/chat/completions"
URL = paths.env("URL", DEFAULT_URL)
_MODEL_NAME = None


class ServerDown(Exception):
    """The model server is unreachable or died mid-request."""


class BadOutput(Exception):
    """The model's answer was not valid JSON (or kept looping)."""


class RequestRejected(BadOutput):
    """The server answered 4xx (e.g. 400 "request exceeds the available context size"); retrying won't help."""

    def __init__(self, status: int, body: str):
        super().__init__(f"server rejected the request: HTTP {status}: {body[:300]}")
        self.status, self.body = status, body


LAST_REASONING: list = [""]  # reasoning text of the latest streamed answer (planning feeds it back)
LAST_TIMINGS: dict = {}  # llama-server `timings` of the latest streamed answer (predicted_per_second = decode speed)


class Usage(NamedTuple):
    prompt_tokens: int
    completion_tokens: int
    seconds: float


def health() -> bool:
    """True when the server answers /health with 200."""
    try:
        with urllib.request.urlopen(URL.split("/v1/")[0] + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 — any failure means "not up"
        return False


def model_name() -> str:
    """Name of the model the server runs (from /v1/models, cached), for transcript headers."""
    global _MODEL_NAME
    if _MODEL_NAME is None:
        try:
            with urllib.request.urlopen(URL.replace("/chat/completions", "/models"), timeout=1) as r:
                _MODEL_NAME = json.load(r)["data"][0]["id"].removesuffix(".gguf")
        except Exception:  # noqa: BLE001 — a header must never break a run
            _MODEL_NAME = "local model"
    return _MODEL_NAME


class ReasoningLoop(ValueError):
    """The model's reasoning started repeating itself; the stream was cut before it wasted max_tokens."""


def is_looping(text: str, window: int = 60, repeats: int = 4, horizon: int = 1500) -> bool:
    """True when the last `window` chars occur `repeats`+ times in the last `horizon` chars."""
    if len(text) < window * repeats:
        return False
    return text[-horizon:].count(text[-window:]) >= repeats


DEFAULT_SAMPLING = {"frequency_penalty": 0.3}
SAMPLING_KEYS = {"repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty", "top_p", "top_k",
                 "min_p", "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n"}


def sampling_params() -> dict:
    """Extra llama.cpp sampling fields from ADIN_SAMPLING (JSON), e.g. '{"repeat_penalty": 1.1}'.
    Unknown keys are dropped so the env cannot change the prompt, schema or token limits. Unset = DEFAULT_SAMPLING
    (won the bench, see README "Reasoning loops"); set it to '' to send plain sampling."""
    raw = paths.env_raw("SAMPLING")
    if raw is None:
        return dict(DEFAULT_SAMPLING)
    raw = raw.strip()
    if not raw:
        return {}
    try:
        d = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"ADIN_SAMPLING is not JSON: {raw!r}") from e
    return {k: v for k, v in d.items() if k in SAMPLING_KEYS}


def template_kwargs(effort: str, thinking: bool = False) -> dict:
    """chat_template_kwargs for whichever model the server runs: gpt-oss reads reasoning_effort, Qwen3 reads
    enable_thinking (off: 96% first-try vs 50% with thinking on the bench, 8x faster); each template ignores the
    other's key. `thinking` turns it on for one call (the --plan stage). ADIN_TEMPLATE_KWARGS (JSON) overrides,
    e.g. '{"enable_thinking": true}'."""
    extra = paths.env("TEMPLATE_KWARGS").strip()
    return {"reasoning_effort": effort, "enable_thinking": thinking, **(json.loads(extra) if extra else {})}


class _NoView:
    """Stand-in for a View when nobody renders the reasoning."""
    meter = None

    def thinking_start(self): pass
    def thinking(self, text): pass
    def thinking_end(self): pass


def _stream(system, user, schema, view, name, max_tokens, effort, temperature, on_delta=None, thinking=False):
    """Stream one answer. Returns (content, usage dict or None, seconds). Raises ReasoningLoop on a loop;
    network errors propagate unchanged."""
    body = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
        "reasoning_effort": effort, "chat_template_kwargs": template_kwargs(effort, thinking),
        "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema}},
        **sampling_params(),
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    content, reasoning, usage, t0 = "", "", None, time.time()
    LAST_TIMINGS.clear()
    LAST_REASONING[0] = ""
    view.thinking_start()
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            if isinstance(chunk.get("timings"), dict):
                LAST_TIMINGS.update(chunk["timings"])
            if not chunk.get("choices"):
                continue
            delta = chunk["choices"][0].get("delta", {})
            if delta.get("reasoning_content"):
                if on_delta:
                    on_delta(delta["reasoning_content"])
                view.thinking(delta["reasoning_content"])
                reasoning += delta["reasoning_content"]
                LAST_REASONING[0] = reasoning
                if is_looping(reasoning):
                    view.thinking_end()
                    if getattr(view, "meter", None) is not None:
                        view.meter.add(0, len(reasoning) // 4, time.time() - t0)  # estimate: stream was cut
                    raise ReasoningLoop(reasoning[-60:])
            if delta.get("content"):
                if on_delta:
                    on_delta(delta["content"])
                content += delta["content"]
    view.thinking_end()
    return content, usage, time.time() - t0


def ask_json(system, user, schema, view, name="out", max_tokens=2000, effort="low", temperature=0.0):
    """Stream one schema-constrained JSON answer; reasoning goes to view.thinking(). Raises ReasoningLoop when
    the reasoning repeats itself (gpt-oss at temperature 0 sometimes loops one sentence until max_tokens)."""
    content, usage, dt = _stream(system, user, schema, view, name, max_tokens, effort, temperature)
    meter = getattr(view, "meter", None)
    if meter is not None:
        meter.add(usage["prompt_tokens"] if usage else 0, usage["completion_tokens"] if usage else 0, dt)
    stats = f"{dt:.1f}s · {usage['prompt_tokens']} in / {usage['completion_tokens']} out tokens" if usage else f"{dt:.1f}s"
    return json.loads(content), stats


def ask_action(system: str, user: str, schema: dict, max_tokens: int = 4096, temperature: float = 0.0,
               on_delta: Callable[[str], None] | None = None, thinking: bool = False):
    """One agent step: returns (parsed dict, Usage). A reasoning loop is cut and retried once, warmer.
    `thinking` turns on the model's reasoning for this call (Qwen3 enable_thinking).
    `on_delta` gets each streamed content or reasoning delta (for live watching).
    Raises ServerDown (unreachable / died mid-stream) or BadOutput (not JSON, or looped twice)."""
    for attempt, temp in enumerate((temperature, max(temperature, 0.3))):
        try:
            content, usage, dt = _stream(system, user, schema, _NoView(), "action", max_tokens, "low", temp, on_delta,
                                       thinking)
        except ReasoningLoop as e:
            if attempt:
                raise BadOutput(f"reasoning looped twice: {e}") from e
            continue
        except urllib.error.HTTPError as e:  # before URLError: it is a subclass
            body = e.read().decode(errors="replace") if hasattr(e, "read") else ""
            if 400 <= e.code < 500:
                raise RequestRejected(e.code, body) from e
            raise ServerDown(f"model server error at {URL}: HTTP {e.code}: {body[:200]}") from e
        except ValueError as e:  # malformed SSE data line (ReasoningLoop is handled above)
            raise BadOutput(f"malformed stream from server: {e}") from e
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            raise ServerDown(f"model server unreachable at {URL}: {e}") from e
        try:
            action = json.loads(content)
        except ValueError as e:
            raise BadOutput(f"model did not return valid JSON: {content[:200]!r}") from e
        if not isinstance(action, dict):
            raise BadOutput(f"model returned {type(action).__name__}, not an object")
        u = usage or {}
        return action, Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), dt)
    raise BadOutput("unreachable")  # pragma: no cover
