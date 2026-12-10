"""HTTP client for the local llama-server: streamed, schema-constrained JSON answers.

ask_json (v1 API, takes a View) and ask_action (v2, returns (dict, Usage)) share one streaming core.
"""
import http.client
import json
import os
import re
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
LAST_RAW: list = []  # every SSE data line of the latest streamed answer (dumped when the answer is not usable)
LAST_CALLS: list = []  # [{"name", "arguments"}] the latest answer's native tool calls, streamed in pieces
LAST_TOOL_NAMES: list = []  # names the server took out of the latest answer as tool calls (strata_rejected_tool_calls)
LAST_TIMINGS: dict = {}
_PROMPT_VALIDATED: list = []  # cached: does the server only prompt for JSON (no constrained decoding)?  # llama-server `timings` of the latest streamed answer (predicted_per_second = decode speed)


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


def prompt_validated() -> bool:
    """True when the server has no grammar decoder (PolyStrata: "constrained_decoding": false in /v1/status), so
    response_format would only prompt for JSON and fail the answer when the model writes a tool call instead.
    ADIN_CONSTRAINED=0/1 overrides; asked once per process."""
    forced = paths.env("CONSTRAINED")
    if forced in ("0", "1"):
        return forced == "0"
    if not _PROMPT_VALIDATED:
        ok = False
        try:
            with urllib.request.urlopen(URL.split("/v1/")[0] + "/v1/status", timeout=2) as r:
                so = json.load(r).get("structured_output") or {}
                ok = so.get("constrained_decoding") is False
        except Exception:  # noqa: BLE001 — llama-server has no /v1/status: it decodes with the grammar
            ok = False
        _PROMPT_VALIDATED.append(ok)
    return _PROMPT_VALIDATED[0]


NATIVE_NOTE = ("Reply by calling exactly one tool: the tool's name is the action, its arguments are the action's "
               "args plus a short note. Write no other text.")


def native_tools(schema: dict) -> list:
    """The schema's actions as declared tools, when the server has no grammar decoder (prompt_validated) and the
    schema picks an action; [] otherwise or with ADIN_NATIVE_TOOLS=0. Arguments stay free-form: the
    system prompt says what each action takes."""
    names = (((schema or {}).get("properties") or {}).get("action") or {}).get("enum") or []
    if not names or paths.env("NATIVE_TOOLS") == "0" or not prompt_validated():
        return []
    from .prompts import TOOL_HELP, TOOL_PARAMS
    out = []
    for n in names:
        if not isinstance(n, str):
            continue
        props, required = TOOL_PARAMS.get(n, ({}, []))
        out.append({"type": "function", "function": {
            "name": n, "description": TOOL_HELP.get(n, f"the {n} action, as the system prompt describes it"),
            "parameters": {"type": "object", "properties": {**props, "note": {"type": "string"}},
                           "required": list(required), "additionalProperties": n not in TOOL_PARAMS}}})
    return out


def schema_directive(schema: dict) -> str:
    return ("OUTPUT FORMAT: reply with exactly one JSON object that matches this JSON Schema, and nothing else: no "
            "Markdown, no code fences, no <tool_call> markup, no text outside the JSON. Every action is a field of "
            "this object, never a tool call.\nJSON Schema:\n" + json.dumps(schema, separators=(",", ":")))


_XML_CALL = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.S)
_XML_PARAM = re.compile(r"<parameter=([\w.-]+)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=)|$)", re.S)


def _first_object(text: str):
    """The first JSON object in text (inside a ``` fence or <tool_call> block or bare), or None."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            value, _ = dec.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _param(v: str):
    try:
        return json.loads(v)
    except ValueError:
        return v


def _call(name: str, args) -> dict:
    """An action dict from a call's name and arguments; a "note" written among the arguments moves out."""
    args = dict(args) if isinstance(args, dict) else {}
    note = args.pop("note", "")
    return {"action": name, "args": args, "note": note if isinstance(note, str) else ""}


_NO_ARG_ACTIONS = ("check", "done")


_PATH_TOKEN = re.compile(r"^([\w@.\-\[\]()]+(?:/[\w@.\-\[\]()]+)*\.?[\w]*)(?::(\d+)-(\d+))?$")


def _plain_paths(content: str, names) -> dict | None:
    """`read a.tsx, b/c.ts` or `read a.tsx:1-80` or `list src`: a one-line read or list of path tokens, no JSON."""
    line = content.strip()
    if "\n" in line:
        return None
    head, _, rest = line.partition(" ")
    if head not in ("read", "list") or head not in (names or ("read", "list")):
        return None
    toks = [t for t in re.split(r"[,\s]+", rest.strip().rstrip(".")) if t]
    found = [_PATH_TOKEN.match(t) for t in toks]
    if not toks or not all(found) or not all("/" in t or "." in t for t in toks):
        return None
    if head == "list":
        return _call("list", {"path": found[0].group(1)}) if len(found) == 1 else None
    if len(found) == 1:
        m = found[0]
        return _call("read", {"path": m.group(1), **({"start": int(m.group(2)), "end": int(m.group(3))} if m.group(2) else {})})
    return _call("read", {"paths": [m.group(1) for m in found]})


def parse_answer(content: str, schema: dict, tool_names=()) -> dict:
    """The answer as one dict, from what a model without a grammar decoder writes: bare or fenced JSON, a Qwen
    tool call (<tool_call>{"name":…,"arguments":…}</tool_call>, <function=NAME><parameter=…>…, or the broken
    <function=NAME{…}), the history's short form `NAME {args}`, a bare `check`/`done`, prose that names an action
    before its arguments, or only a call's arguments when the server took the call's name out (tool_names).
    Raises ValueError when nothing reads."""
    content = content or ""
    props = (schema or {}).get("properties") or {}
    wants_action = "action" in props
    names = [n for n in ((props.get("action") or {}).get("enum") or []) if isinstance(n, str)]
    m = _XML_CALL.search(content)
    if m and wants_action and _XML_PARAM.search(m.group(2)):
        return _call(m.group(1), {k: _param(v) for k, v in _XML_PARAM.findall(m.group(2))})
    obj = _first_object(content)
    if not wants_action:
        if obj is None:
            raise ValueError(f"no JSON object in {content[:200]!r}")
        return obj
    if obj is not None and "action" in obj:
        return obj
    if obj is not None and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), (dict, str)):
        args = obj["arguments"]
        return _call(obj["name"], _param(args) if isinstance(args, str) else args)
    brace = content.find("{")
    head = content[:brace] if brace >= 0 else content
    if names and obj is not None:  # `read {…}`, `<function=read{…}`, `Let me read the files {…}`: the last name before it
        hits = [(mm.start(), mm.group(1)) for mm in re.finditer(r"(?<![\w-])(%s)(?![\w-])" % "|".join(map(re.escape, names)),
                                                                head)]
        if hits:
            return _call(max(hits)[1], obj)
    if obj is not None and tool_names:  # the server kept only the call's arguments
        return _call(tool_names[0], obj)
    words = content.strip().split()
    plain = _plain_paths(content, names) if obj is None else None
    if plain:
        return plain
    if obj is None and words and words[0] in _NO_ARG_ACTIONS and words[0] in (names or _NO_ARG_ACTIONS):
        return _call(words[0], {})
    if obj is None and tool_names and not content.strip():
        return _call(tool_names[0], {})
    raise ValueError(f"no action in {content[:200]!r}")


class _NoView:
    """Stand-in for a View when nobody renders the reasoning."""
    meter = None

    def thinking_start(self): pass
    def thinking(self, text): pass
    def thinking_end(self): pass


def _dump_prompt(system: str, user: str, name: str) -> None:
    """ADIN_DUMP_PROMPTS=<dir>: every request's system and user text as one JSON file (probes replay them)."""
    folder = paths.env("DUMP_PROMPTS")
    if not folder:
        return
    try:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"prompt-{time.time():.3f}-{os.getpid()}.json"), "w") as fh:
            json.dump({"name": name, "system": system, "user": user}, fh)
    except OSError:
        pass


def _stream(system, user, schema, view, name, max_tokens, effort, temperature, on_delta=None, thinking=False):
    """Stream one answer. Returns (content, usage dict or None, seconds). Raises ReasoningLoop on a loop;
    network errors propagate unchanged."""
    constrained = not prompt_validated()
    tools = native_tools(schema)
    if tools:  # the server forces a call (tool_choice required): the actions are tools
        system = system + "\n\n" + NATIVE_NOTE
    elif not constrained:  # the server would only prompt and validate: prompt here, parse and validate in parse_answer
        system = system + "\n\n" + schema_directive(schema)
    body = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
        "reasoning_effort": effort, "chat_template_kwargs": template_kwargs(effort, thinking),
        **({"response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}}
           if constrained else {}),
        **({"tools": tools, "tool_choice": "required"} if tools else {}),
        **sampling_params(),
    }
    _dump_prompt(system, user, name)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    content, reasoning, usage, t0 = "", "", None, time.time()
    LAST_TIMINGS.clear()
    LAST_RAW.clear()
    LAST_TOOL_NAMES.clear()
    LAST_CALLS.clear()
    LAST_REASONING[0] = ""
    view.thinking_start()
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            LAST_RAW.append(line[6:])
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for c in chunk.get("strata_rejected_tool_calls") or []:  # PolyStrata: a tool call of an undeclared name
                if isinstance(c, dict) and c.get("name"):
                    LAST_TOOL_NAMES.append(c["name"])
            if isinstance(chunk.get("timings"), dict):
                LAST_TIMINGS.update(chunk["timings"])
            if not chunk.get("choices"):
                continue
            delta = chunk["choices"][0].get("delta", {})
            for tc in delta.get("tool_calls") or []:  # a native call streams its name, then its arguments in pieces
                i = tc.get("index", 0) if isinstance(tc.get("index"), int) else 0
                while len(LAST_CALLS) <= i:
                    LAST_CALLS.append({"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                LAST_CALLS[i]["name"] += fn.get("name") or ""
                LAST_CALLS[i]["arguments"] += fn.get("arguments") or ""
                if on_delta and fn.get("arguments"):
                    on_delta(fn["arguments"])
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
    if prompt_validated():
        content = json.dumps(parse_answer(content, schema, LAST_TOOL_NAMES))
    meter = getattr(view, "meter", None)
    if meter is not None:
        meter.add(usage["prompt_tokens"] if usage else 0, usage["completion_tokens"] if usage else 0, dt)
    stats = f"{dt:.1f}s · {usage['prompt_tokens']} in / {usage['completion_tokens']} out tokens" if usage else f"{dt:.1f}s"
    return json.loads(content), stats


def dump_bad_output(reason: str) -> str:
    """Write the latest answer's raw stream to <home>/bad-output/ (for diagnosing a model or server); returns the path."""
    d = paths.home() / "bad-output"
    try:
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl"
        f.write_text("\n".join([json.dumps({"reason": reason, "reasoning": LAST_REASONING[0]}), *LAST_RAW]) + "\n")
        return str(f)
    except OSError:
        return ""


PROSE_REMINDER = ("Your last reply was prose, not an action: {!r}. Reply with ONLY the JSON object of your next "
                  "action, like {{\"action\": \"read\", \"args\": {{\"path\": \"...\"}}, \"note\": \"...\"}}: "
                  "no text before or after it.")


def _native_action():
    """The first native call of the latest answer as an action dict, or None (no call, or arguments not JSON)."""
    if not LAST_CALLS or not LAST_CALLS[0]["name"]:
        return None
    raw = LAST_CALLS[0]["arguments"].strip() or "{}"
    try:
        args = json.loads(raw)
    except ValueError:
        return None
    return _call(LAST_CALLS[0]["name"], args if isinstance(args, dict) else {})


def ask_action(system: str, user: str, schema: dict, max_tokens: int = 4096, temperature: float = 0.0,
               on_delta: Callable[[str], None] | None = None, thinking: bool = False):
    """One agent step: returns (parsed dict, Usage). A reasoning loop is cut and retried once, warmer.
    `thinking` turns on the model's reasoning for this call (Qwen3 enable_thinking).
    `on_delta` gets each streamed content or reasoning delta (for live watching).
    Raises ServerDown (unreachable / died mid-stream) or BadOutput (not JSON, or looped twice)."""
    reminded = False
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
            action = (_native_action() or parse_answer(content, schema, LAST_TOOL_NAMES)) if prompt_validated() \
                else json.loads(content)
        except ValueError as e:
            dump_bad_output(f"not JSON: {content[:200]!r}")
            if prompt_validated() and not reminded and not attempt:  # no grammar: one more try, told plainly
                reminded = True
                user = user + "\n\n" + PROSE_REMINDER.format(content[:300])
                continue
            raise BadOutput(f"model did not return valid JSON: {content[:200]!r}") from e
        if not isinstance(action, dict):
            raise BadOutput(f"model returned {type(action).__name__}, not an object")
        if "action" in schema.get("required", []) and "action" not in action:
            dump_bad_output(f"no action key: {content[:200]!r}")
        u = usage or {}
        return action, Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), dt)
    raise BadOutput("unreachable")  # pragma: no cover
