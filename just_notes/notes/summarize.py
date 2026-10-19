"""Meeting notes from a transcript with an on-device model (llama.cpp, no cloud).

The notes have a fixed shape (NOTES_SCHEMA): a short summary, key points, decisions and action
items (who, what, when), each pointing at the transcript time where it was said, so the app can
show the moment it came from. The output is held to that shape by a grammar, so every model is
read the same way.

Two ways to read a long meeting:
- "single": the whole transcript in one call;
- "chunked": notes for each stretch of about 10 minutes, then one call that merges them.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

SYSTEM = (
    "You write meeting notes from a transcript. Each line is \"[mm:ss] Speaker: words\".\n"
    "Rules:\n"
    "- Use only what was said. Never add a name, date, number or fact that is not in the transcript.\n"
    "- Keep the meaning exactly. Keep every \"not\" and \"no\": if someone said they will not do something, the note says they will not.\n"
    "- summary: two to four plain sentences on what the meeting was about and where it ended.\n"
    "- key_points: the main things discussed, one short sentence each.\n"
    "- decisions: only what the group agreed or decided. Leave it empty if nothing was decided.\n"
    "- action_items: tasks someone will do after the meeting. who: the name or speaker label as said, "
    "or \"\" if nobody was named. when: the deadline as said, or \"\" if none was given.\n"
    "- at: the [mm:ss] time of the line where it was said.\n"
    "- Write plain sentences in English. No dashes, no semicolons, no filler such as \"overall\" or \"in summary\"."
)

MERGE = (
    "These are notes from consecutive parts of one meeting, in order. Merge them into the notes for the "
    "whole meeting, in the same shape. Remove repeats, keep each item's at time, and keep the meaning "
    "exactly. Add nothing that is not in the parts. The summary covers the whole meeting."
)

_AT = {"type": "string", "pattern": "^[0-9]{1,3}:[0-5][0-9]$"}
_ITEM = {"type": "object", "properties": {"text": {"type": "string"}, "at": _AT}, "required": ["text", "at"]}
NOTES_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "key_points": {"type": "array", "items": _ITEM, "maxItems": 12},
        "decisions": {"type": "array", "items": _ITEM, "maxItems": 12},
        "action_items": {
            "type": "array",
            "maxItems": 15,
            "items": {"type": "object",
                      "properties": {"who": {"type": "string"}, "what": {"type": "string"}, "when": {"type": "string"}, "at": _AT},
                      "required": ["who", "what", "when", "at"]},
        },
    },
    "required": ["summary", "key_points", "decisions", "action_items"],
}


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


def format_transcript(turns: List[dict]) -> str:
    """turns: [{"speaker", "start", "text"}] in time order. A speaker's back-to-back turns join up."""
    lines: List[list] = []
    for t in turns:
        text = t["text"].strip()
        if not text:
            continue
        if lines and lines[-1][1] == t["speaker"]:
            lines[-1][2] += " " + text
        else:
            lines.append([t["start"], t["speaker"], text])
    return "\n".join(f"[{clock(start)}] {speaker}: {text}" for start, speaker, text in lines)


def chunks(turns: List[dict], minutes: float = 10.0) -> List[List[dict]]:
    """Consecutive stretches of about `minutes`, cut between turns."""
    out: List[List[dict]] = []
    for t in turns:
        if not out or t["start"] - out[-1][0]["start"] >= minutes * 60:
            out.append([])
        out[-1].append(t)
    return out


class NotesError(Exception):
    """The model's answer can't be used. Keeps the time it took and what it wrote, for the test results."""

    def __init__(self, message: str, stats=None, raw: str = ""):
        super().__init__(message)
        self.stats, self.raw = stats, raw


@dataclass
class CallStats:
    prompt_tokens: int = 0
    output_tokens: int = 0
    prompt_sec: float = 0.0
    output_sec: float = 0.0
    total_sec: float = 0.0
    calls: int = 0

    def add(self, other: "CallStats") -> None:
        for k in ("prompt_tokens", "output_tokens", "prompt_sec", "output_sec", "total_sec", "calls"):
            setattr(self, k, getattr(self, k) + getattr(other, k))


@dataclass
class Notes:
    data: dict
    stats: CallStats = field(default_factory=CallStats)
    raw: List[str] = field(default_factory=list)


class NotesModel:
    """A GGUF model prompted through its own chat template, with thinking turned off."""

    def __init__(self, path: Path, n_ctx: int = 32768, gpu: bool = True):
        import llama_cpp
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from llama_cpp import Llama, LlamaGrammar

        started = time.time()
        self.path = Path(path)
        # The attention cache in 8 bits: half the memory, so an hour of meeting fits in one call
        self.llm = Llama(model_path=str(path), n_ctx=n_ctx, n_gpu_layers=-1 if gpu else 0, n_batch=512,
                         flash_attn=True, type_k=llama_cpp.GGML_TYPE_Q8_0, type_v=llama_cpp.GGML_TYPE_Q8_0, verbose=False)
        self.load_sec = time.time() - started
        self.n_ctx = n_ctx
        template = self.llm.metadata.get("tokenizer.chat_template")
        if not template:
            raise ValueError(f"{self.path.name} has no chat template")

        def fail(message):
            raise ValueError(message)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = env.from_string(template)
        self.raise_exception = fail
        self.grammar = LlamaGrammar.from_json_schema(json.dumps(NOTES_SCHEMA), verbose=False)

    def prompt(self, system: str, user: str) -> List[int]:
        text = self.template.render(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    add_generation_prompt=True, enable_thinking=False, bos_token="", eos_token="",
                                    raise_exception=self.raise_exception)
        return self.llm.tokenize(text.encode("utf-8"), add_bos=True, special=True)

    def tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def notes(self, system: str, user: str, max_tokens: int = 1500) -> tuple:
        """(notes dict, CallStats, raw text). Raises ValueError if the prompt doesn't fit."""
        import llama_cpp

        tokens = self.prompt(system, user)
        if len(tokens) + max_tokens > self.n_ctx:
            raise ValueError(f"prompt of {len(tokens)} tokens doesn't fit in {self.n_ctx}")
        llama_cpp.llama_perf_context_reset(self.llm.ctx)
        started = time.time()
        result = self.llm.create_completion(tokens, max_tokens=max_tokens, temperature=0.0, repeat_penalty=1.05,
                                            grammar=self.grammar)
        total = time.time() - started
        perf = llama_cpp.llama_perf_context(self.llm.ctx)
        raw = result["choices"][0]["text"]
        stats = CallStats(prompt_tokens=len(tokens), output_tokens=result["usage"]["completion_tokens"],
                          prompt_sec=perf.t_p_eval_ms / 1000, output_sec=perf.t_eval_ms / 1000, total_sec=total, calls=1)
        if result["choices"][0]["finish_reason"] == "length":
            raise NotesError(f"never finished ({max_tokens} tokens)", stats, raw)
        try:
            return json.loads(raw, strict=False), stats, raw  # the grammar lets a line break into a string
        except ValueError as e:
            raise NotesError(f"not readable: {e}", stats, raw) from None


def summarize(model: NotesModel, turns: List[dict], approach: str = "single", chunk_minutes: float = 10.0) -> Notes:
    if approach == "single":
        data, stats, raw = model.notes(SYSTEM, format_transcript(turns))
        return Notes(data, stats, [raw])
    if approach != "chunked":
        raise ValueError(approach)
    total, raws, parts = CallStats(), [], []
    for part in chunks(turns, chunk_minutes):
        data, stats, raw = model.notes(SYSTEM, format_transcript(part), max_tokens=900)
        total.add(stats)
        raws.append(raw)
        parts.append({"from": clock(part[0]["start"]), "to": clock(part[-1].get("end", part[-1]["start"])), "notes": data})
    data, stats, raw = model.notes(MERGE, json.dumps(parts, ensure_ascii=False))
    total.add(stats)
    raws.append(raw)
    return Notes(data, total, raws)


def to_markdown(data: dict, title: Optional[str] = None) -> str:
    """Notes as Markdown for copying or export."""
    out = [f"# {title}", ""] if title else []
    out += ["## Summary", "", data.get("summary", "").strip(), ""]
    for key, heading in (("key_points", "Key points"), ("decisions", "Decisions")):
        if data.get(key):
            out += [f"## {heading}", ""] + [f"- {i['text'].strip()} ({i['at']})" for i in data[key]] + [""]
    if data.get("action_items"):
        out += ["## Action items", ""]
        for a in data["action_items"]:
            who = a["who"].strip() or "Not assigned"
            when = f", by {a['when'].strip()}" if a.get("when", "").strip() else ""
            out.append(f"- {who}: {a['what'].strip()}{when} ({a['at']})")
        out.append("")
    return "\n".join(out).rstrip() + "\n"
