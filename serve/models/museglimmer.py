"""The Muse-Glimmer-1.5 dialect: recipient-addressed message blocks and ATEM XML tool calls.

Each assistant turn is a sequence of blocks opened by `<|start|>assistant to=RECIPIENT<|message|>` and closed by
`<|eom|>` (another block follows) or `<|eot|>` (end of turn):
  - `self`: private reasoning (`reasoning` events)
  - `commentary` / `user`: user-visible output (`content` events)
  - `<tool_name>`: ATEM tool call `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`
"""
from __future__ import annotations

import html
import json
import re
import time

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS = "<|begin_of_text|>"
EOS = "<|end_of_text|>"
START = "<|start|>"
MSG = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
IMAGE_PAD = "<|patch|>"
VIDEO_PAD = "<|video|>"
OWN_TOKENS = (BOS, EOS, START, MSG, EOM, EOT, IMAGE_PAD, VIDEO_PAD)
MARK0 = 0xF2500

_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]*)"\s*>')
_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>', re.DOTALL)


def _parse_atem_calls(body: str, tool_map: dict[str, dict]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    pos = 0
    while True:
        m = _INVOKE_RE.search(body, pos)
        if not m:
            break
        name = html.unescape(m.group(1)).strip()
        end = body.find("</atem:invoke>", m.end())
        if end < 0:
            end = len(body)
        inner = body[m.end():end]
        props = frontend._tool_properties(tool_map.get(name))
        args: dict = {}
        for pm in _PARAM_RE.finditer(inner):
            k = html.unescape(pm.group(1))
            raw = pm.group(2)
            args[k] = frontend._decode_param(raw, props.get(k))
        if name:
            calls.append(ToolCall(name=name, arguments=args))
        pos = end + len("</atem:invoke>")
    return calls


class MuseGlimmerParser:
    """Incremental parser for Muse-Glimmer's `to=RECIPIENT<|message|>...<|eom|>` blocks."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.thinking = thinking
        self.stream_tools = stream_tools
        self.tool_map = {t.get("name"): t for t in tools or [] if isinstance(t, dict) and t.get("name")}
        self.has_tools = bool(tools)
        # Generation prompt ends with `<|start|>assistant` (thinking=True or tools) or `<|start|>assistant to=user<|message|>` (thinking=False, no tools)
        self.state = "header" if (thinking or self.has_tools) else "content"
        self.recipient = "user" if self.state == "content" else ""
        self.buf = ""
        self.tool_buf = ""

    def _step(self, out: list[Event]) -> bool:
        if self.state == "between":
            if not self.buf:
                return False
            if self.buf.startswith(EOM):
                self.buf = self.buf[len(EOM):]
                return True
            if self.buf.startswith(EOT):
                self.buf = self.buf[len(EOT):]
                return True
            prefix = START + "assistant"
            if self.buf.startswith(prefix):
                self.buf = self.buf[len(prefix):]
                self.state = "header"
                return True
            if any(m.startswith(self.buf) for m in (prefix, EOM, EOT)):
                return False
            # Fallback: stray text outside a header goes straight to content
            idx = self.buf.find(START)
            if idx >= 0:
                if idx > 0:
                    out.append(Event("content", self.buf[:idx]))
                self.buf = self.buf[idx:]
                return True
            keep = frontend.hold_back(self.buf, (START, EOM, EOT))
            if len(self.buf) > keep:
                out.append(Event("content", self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
            return False

        if self.state == "header":
            mi = self.buf.find(MSG)
            if mi < 0:
                return False
            hdr = self.buf[:mi].strip()
            self.buf = self.buf[mi + len(MSG):]
            recip = "user"
            if "to=" in hdr:
                recip = hdr.split("to=", 1)[1].strip()
            self.recipient = recip
            if recip == "self":
                self.state = "reasoning"
            elif recip in ("user", "commentary", ""):
                self.state = "content"
            else:
                self.state = "tool" if self.has_tools else "content"
                self.tool_buf = ""
            return True

        if self.state in ("reasoning", "content"):
            eom_i = self.buf.find(EOM)
            eot_i = self.buf.find(EOT)
            start_i = self.buf.find(START)
            hits = [(i, tok) for i, tok in ((eom_i, EOM), (eot_i, EOT), (start_i, START)) if i >= 0]
            if hits:
                cut, tok = min(hits, key=lambda x: x[0])
                if cut > 0:
                    out.append(Event(self.state, self.buf[:cut]))
                self.buf = self.buf[cut + (0 if tok == START else len(tok)):]
                self.state = "between"
                return True
            keep = frontend.hold_back(self.buf, (EOM, EOT, START))
            if len(self.buf) > keep:
                out.append(Event(self.state, self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
            return False

        # self.state == "tool"
        eom_i = self.buf.find(EOM)
        eot_i = self.buf.find(EOT)
        start_i = self.buf.find(START)
        hits = [(i, tok) for i, tok in ((eom_i, EOM), (eot_i, EOT), (start_i, START)) if i >= 0]
        if hits:
            cut, tok = min(hits, key=lambda x: x[0])
            self.tool_buf += self.buf[:cut]
            self.buf = self.buf[cut + (0 if tok == START else len(tok)):]
            self._emit_tool(out)
            self.state = "between"
            return True
        keep = frontend.hold_back(self.buf, (EOM, EOT, START))
        if len(self.buf) > keep:
            self.tool_buf += self.buf[:len(self.buf) - keep]
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _emit_tool(self, out: list[Event]) -> None:
        calls = _parse_atem_calls(self.tool_buf, self.tool_map)
        if not calls:
            if self.tool_buf:
                out.append(Event("content", self.tool_buf))
        else:
            for call in calls:
                if self.stream_tools:
                    out.append(Event("tool_start", call=call))
                    out.append(Event("tool_args", json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":")), call=call))
                out.append(Event("tool_call", call=call))
        self.tool_buf = ""

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while self._step(out):
            pass
        return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        if self.state == "tool":
            self.tool_buf += self.buf
            self.buf = ""
            # a call the reply ends inside (the token cap, a stop) is dropped with what it has of its arguments: sent as
            # a call it would run without the rest
            opened = [m.start() for m in _INVOKE_RE.finditer(self.tool_buf)]
            at = opened[-1] if opened else self.tool_buf.rfind("<atem:")
            if at >= 0 and self.tool_buf.find("</atem:invoke>", at) < 0:
                self.tool_buf = self.tool_buf[:at] if opened[:-1] else ""
            self._emit_tool(out)
        elif self.buf and self.state in ("reasoning", "content"):
            out.append(Event(self.state, self.buf))
            self.buf = ""
        else:
            self.buf = ""
        return out


class _Renderer:
    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        kw = dict(kwargs)
        enable_thinking = kw.pop("enable_thinking", True)
        kw.setdefault("bos_token", BOS)
        kw.setdefault("strftime_now", lambda fmt: time.strftime(fmt))
        # Ensure tool_call.function.arguments is a dict as required by Muse-Glimmer's Jinja template.
        # The template also names each tool result after its call. The server orders a turn's results by their calls and
        # drops the ids, so the n-th result of a run answers the turn's n-th call.
        norm_msgs = []
        calls: list[dict] = []
        n = 0
        for m in messages:
            if m.get("role") == "tool":
                if not m.get("name"):
                    m = dict(m, name=calls[n]["function"].get("name") or "tool" if n < len(calls) else "tool")
                n += 1
            else:
                calls, n = [], 0
            if m.get("role") == "assistant" and m.get("tool_calls"):
                m = dict(m)
                new_tcs = []
                for tc in m["tool_calls"]:
                    tc = dict(tc)
                    fn = dict(tc.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    if not isinstance(args, dict):
                        args = {}
                    fn["arguments"] = args
                    tc["function"] = fn
                    new_tcs.append(tc)
                m["tool_calls"] = calls = new_tcs
            norm_msgs.append(m)
        rendered = self.inner.render(norm_msgs, tools=tools, add_generation_prompt=add_generation_prompt, **kw)
        if add_generation_prompt and enable_thinking is False and not tools:
            rendered += " to=user" + MSG
        return rendered


class MuseGlimmer(Dialect):
    name = "museglimmer"
    stop_texts = (EOT, EOS)
    reasoning_close = EOM
    answer_lead = START + "assistant to=user" + MSG
    call_header = START + "assistant"
    call_newlines = 0
    image_pad = IMAGE_PAD
    video_pad = VIDEO_PAD
    thinks_in_blocks = True
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return "xhigh" if level == "max" else level

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        out.pop("preserve_reasoning", None)
        if out.get("enable_thinking") is False:
            out.setdefault("reasoning_effort", "low")
        return out

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MuseGlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        own = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS)}
        tags = {**frontend.literal_tags(controls), **own}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def forced_opening(self, name):
        if name is None:
            return ""
        return f" to={name}{MSG}<atem:function_calls>\n<atem:invoke name=\"{html.escape(name, quote=True)}\">\n"
