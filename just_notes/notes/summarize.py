"""Meeting notes from a transcript with an on-device model (llama.cpp, no cloud).

The notes have a fixed shape (NOTES_SCHEMA): a short summary, key points, decisions and action
items (who, what, when), each pointing at the transcript time where it was said, so the app can
show the moment it came from. Models write the JSON freely and it is read leniently (normalize),
so every model is judged on what it says, not on its JSON habits.

Two ways to read a long meeting:
- "single": the whole transcript in one call;
- "chunked": notes for each stretch of about 10 minutes, then one call that merges them.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

SHAPE = ('{"summary": "...", "decisions": [{"text": "...", "at": "mm:ss"}], '
         '"action_items": [{"who": "...", "what": "...", "when": "...", "at": "mm:ss"}], '
         '"open_questions": [{"text": "...", "at": "mm:ss"}], '
         '"key_points": [{"text": "...", "at": "mm:ss"}]}')

FULL_SHAPE = ('{"main_point": "...", "summary": "...", "topics": [{"title": "...", "at": "mm:ss"}], '
              '"decisions": [{"text": "...", "at": "mm:ss"}], '
              '"action_items": [{"who": "...", "what": "...", "when": "...", "at": "mm:ss"}], '
              '"open_questions": [{"text": "...", "at": "mm:ss"}], '
              '"next_steps": [{"text": "...", "at": "mm:ss"}], '
              '"key_points": [{"text": "...", "at": "mm:ss"}]}')

_ASR_AND_GROUNDING_RULES = (
    "- The transcript comes from automatic speech recognition (ASR) of a meeting that mixes Nepali (Devanagari) "
    "and English, often switching languages mid-sentence.\n"
    "- ASR may contain speech errors or English words written phonetically in Devanagari (for example, "
    "\"विस फर फ्लो\" for \"Wispr Flow\" or \"मन्डे\" for \"Monday\"). Fix obvious speech errors from context "
    "(and any custom glossary provided) without changing the speaker's meaning.\n"
    "- Write all notes in clear, plain English.\n"
    "- Use only what was actually said. Keep every negation (\"not\", \"no\", \"छैन\", \"होइन\") intact. "
    "Never invent facts, decisions, deadlines, or action-item owners.\n"
    "- Segments labeled \"Overlapping speech\" mean multiple people spoke at once: never attribute a single owner to an action item from an overlapping segment alone.\n"
)

SYSTEM = (
    "You write accurate, concise English meeting notes from a transcript. Each line is \"[mm:ss] Speaker: words\".\n"
    f"Answer with JSON in exactly this shape:\n{SHAPE}\n"
    "Rules:\n"
    f"{_ASR_AND_GROUNDING_RULES}"
    "- summary: two to four plain sentences covering what the meeting was about, main points, and where it ended.\n"
    "- decisions: every point the group agreed on or settled, one sentence each. Leave it empty ([]) if nothing was decided; never invent decisions.\n"
    "- action_items: every task someone committed to do after the meeting. who: the owner's name or speaker label as said, "
    "or \"\" if nobody was named (never guess or invent an owner). what: clear action description. "
    "when: the deadline in the speaker's words (such as \"Friday\" or \"next meeting\"), or \"\" if none was given "
    "(never invent a deadline and never put a transcript timestamp here).\n"
    "- open_questions: unresolved questions, risks, or blockers raised that were not settled by the end. Leave empty ([]) if none.\n"
    "- key_points: other important facts or topics discussed, one short sentence each.\n"
    "- at: the [mm:ss] time of the line where it was said.\n"
    "- Plain sentences in English. No filler such as \"overall\" or \"in summary\"."
)

CLOUD_SYSTEM = (
    "You write accurate, concise English meeting notes from a transcript. Each line is \"[mm:ss] Speaker: words\".\n"
    f"Answer with JSON in exactly this shape:\n{FULL_SHAPE}\n"
    "Rules:\n"
    f"{_ASR_AND_GROUNDING_RULES}"
    "- main_point: one sentence on what the meeting was for and what it settled.\n"
    "- summary: two to four plain sentences covering what the meeting was about, main points, and where it ended.\n"
    "- topics: the parts of the meeting in order, like chapters (2-6 word title + starting [mm:ss]).\n"
    "- decisions: every point the group agreed on or settled, one sentence each. Leave empty ([]) if nothing was decided; never invent decisions.\n"
    "- action_items: every task someone committed to do after the meeting. who: the owner's name or speaker label as said, "
    "or \"\" if nobody was named (never guess or invent an owner). what: clear action description. "
    "when: the deadline in the speaker's words (such as \"Friday\" or \"next meeting\"), or \"\" if none was given.\n"
    "- open_questions: unresolved questions, risks, or blockers raised that were not settled by the end. Leave empty ([]) if none.\n"
    "- next_steps: what happens after this meeting or when people meet again, only if stated.\n"
    "- key_points: other important facts or topics discussed, one short sentence each.\n"
    "- at: the [mm:ss] time of the line where it was said.\n"
    "- Plain sentences in English. No filler such as \"overall\" or \"in summary\"."
)

MERGE = (
    "These are notes from consecutive parts of one meeting, in order. Merge them into the notes for the "
    f"whole meeting, in exactly this shape:\n{SHAPE}\n"
    "Remove repeats, keep each item's at time, and keep the meaning exactly. Never invent decisions or owners. "
    "The summary covers the whole meeting in two to four sentences."
)

# A second, shorter pass for small local models.
EXTRAS_SHAPE = ('{"main_point": "...", "topics": [{"title": "...", "at": "mm:ss"}], "open_questions": [{"text": "...", "at": "mm:ss"}], '
                '"next_steps": [{"text": "...", "at": "mm:ss"}]}')

EXTRAS = (
    "You read a meeting transcript that may mix Nepali and English with occasional speech errors. "
    "Each line is \"[mm:ss] Speaker: words\".\n"
    f"Answer with JSON in exactly this shape:\n{EXTRAS_SHAPE}\n"
    "Rules:\n"
    "- Fix obvious speech-recognition errors from context; write plain sentences in English.\n"
    "- main_point: one sentence on what the meeting was for and what it settled.\n"
    "- topics: the parts of the meeting in order, like chapters. Each has a short title of two to six words and the "
    "[mm:ss] where that part starts.\n"
    "- open_questions: questions people raised and problems they mentioned that were not settled by the end. "
    "Leave it empty if there were none.\n"
    "- next_steps: what happens after this meeting, and when people meet again, only if someone said so. "
    "Leave it empty if nobody did.\n"
    "- Use only what was said. Keep the meaning exactly and keep every \"not\"."
)

_AT = {"type": "string", "pattern": "^[0-9]{1,3}:[0-5][0-9]$"}
_ITEM = {"type": "object", "properties": {"text": {"type": "string"}, "at": _AT}, "required": ["text", "at"]}
NOTES_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "key_points": {"type": "array", "items": _ITEM, "maxItems": 12},
        "decisions": {"type": "array", "items": _ITEM, "maxItems": 12},
        "open_questions": {"type": "array", "items": _ITEM, "maxItems": 12},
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


def speaker_display_name(label_: str, names: Optional[dict]) -> str:
    """Resolve a speaker key like 'S2', 'U1', or 'Alice' using a {key: display_name} map."""
    if names and names.get(label_):
        return names[label_]
    if re.fullmatch(r"U\d+", label_ or ""):
        return "Unknown speaker"
    m = re.fullmatch(r"S(\d+)", label_ or "")
    return f"Speaker {m[1]}" if m else (label_ or "")


def replace_speaker_names(text: str, names: Optional[dict]) -> str:
    """Replace speaker labels ('S2', 'Speaker 2', or custom keys) with user-assigned names."""
    if not text:
        return text or ""
    names = names or {}
    mapping = {}
    for key, given in names.items():
        if given:
            mapping[key] = given
            m = re.fullmatch(r"S(\d+)", key or "")
            if m:
                mapping[f"Speaker {m[1]}"] = given
    out = re.sub(r"\bS(\d+)\b", lambda m: speaker_display_name(m[0], names), text)
    extra_keys = [k for k in mapping if not re.fullmatch(r"S\d+", k)]
    if extra_keys:
        pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(extra_keys, key=len, reverse=True)) + r")\b")
        out = pattern.sub(lambda m: mapping[m.group(0)], out)
    return out


def apply_names_to_notes(notes: dict, replacements: dict) -> dict:
    """Apply {old_label_or_name: new_name} across a notes dict without altering timestamps."""
    if not notes or not replacements:
        return notes
    keys = [k for k, v in replacements.items() if k and v and k != v]
    if not keys:
        return notes
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True)) + r")\b")
    sub = lambda s: pattern.sub(lambda m: replacements[m.group(0)], s) if isinstance(s, str) and s else s

    out = dict(notes)
    for k in ("main_point", "summary"):
        if k in out:
            out[k] = sub(out[k])
    for k in ("key_points", "decisions", "open_questions", "next_steps"):
        if isinstance(out.get(k), list):
            out[k] = [{**item, "text": sub(item.get("text", ""))} for item in out[k]]
    if isinstance(out.get("topics"), list):
        out["topics"] = [{**item, "title": sub(item.get("title", ""))} for item in out["topics"]]
    if isinstance(out.get("action_items"), list):
        out["action_items"] = [
            {**item, "who": sub(item.get("who", "")), "what": sub(item.get("what", ""))}
            for item in out["action_items"]
        ]
    if isinstance(out.get("numbers"), list):
        out["numbers"] = [{**item, "speaker": sub(item.get("speaker", ""))} for item in out["numbers"]]
    return out


def format_transcript(turns: List[dict], speakers: Optional[dict] = None) -> str:
    """turns: [{"speaker", "start", "text"}] in time order. A speaker's back-to-back turns join up."""
    lines: List[list] = []
    for t in turns:
        text = t["text"].strip()
        if not text:
            continue
        who = speaker_display_name(t["speaker"], speakers) if speakers is not None else t["speaker"]
        if lines and lines[-1][1] == who:
            lines[-1][2] += " " + text
        else:
            lines.append([t["start"], who, text])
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

        from ..ai.llama_backends import load_cpu_backends

        load_cpu_backends()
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

    def close(self) -> None:
        if getattr(self, "llm", None) is not None:
            close_fn = getattr(self.llm, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self.llm = None
        self.grammar = None

    def prompt(self, system: str, user: str) -> List[int]:
        text = self.template.render(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    add_generation_prompt=True, enable_thinking=False, bos_token="", eos_token="",
                                    raise_exception=self.raise_exception)
        return self.llm.tokenize(text.encode("utf-8"), add_bos=True, special=True)

    def tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def _complete(self, tokens: List[int], max_tokens: int, grammar=None) -> tuple:
        import llama_cpp

        llama_cpp.llama_perf_context_reset(self.llm.ctx)
        started = time.time()
        result = self.llm.create_completion(tokens, max_tokens=max_tokens, temperature=0.0, repeat_penalty=1.05, grammar=grammar)
        perf = llama_cpp.llama_perf_context(self.llm.ctx)
        stats = CallStats(prompt_tokens=len(tokens), output_tokens=result["usage"]["completion_tokens"],
                          prompt_sec=perf.t_p_eval_ms / 1000, output_sec=perf.t_eval_ms / 1000,
                          total_sec=time.time() - started, calls=1)
        return result["choices"][0]["text"], result["choices"][0]["finish_reason"], stats

    def notes(self, system: str, user: str, max_tokens: int = 1500) -> tuple:
        """(notes dict as the model wrote it, CallStats, raw text). Raises ValueError if the prompt doesn't fit.

        The model first writes freely: held to the exact shape by a grammar, some models leave whole
        lists empty rather than write an item in a form they didn't choose (Qwen3.5-4B writes key
        points as plain strings). Only an answer that can't be read at all is asked for again under
        the grammar."""
        tokens = self.prompt(system, user)
        if len(tokens) + max_tokens > self.n_ctx:
            raise ValueError(f"prompt of {len(tokens)} tokens doesn't fit in {self.n_ctx}")
        raw, finish, stats = self._complete(tokens, max_tokens)
        data = read_answer(raw) if finish != "length" else None
        if data is None:
            raw2, finish, more = self._complete(tokens, max_tokens, self.grammar)
            stats.add(more)
            raw = raw + "\n----- again, held to the shape -----\n" + raw2
            if finish == "length":
                raise NotesError(f"never finished ({max_tokens} tokens)", stats, raw)
            data = read_answer(raw2)
            if data is None:
                raise NotesError("not readable", stats, raw)
        return data, stats, raw


def read_answer(raw: str) -> Optional[dict]:
    """The JSON object in a model's answer, with or without a ```json fence around it."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1], strict=False)  # a line break inside a string is fine
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


_WORD = re.compile(r"[\w\u0900-\u097F]+")
_COMMON = set("the a an and or of to in on for with is are was were be will we they he she it that this at by as "
              "so but if not no yes i you our their there what which who from have has had do does did can could "
              "would should about into than then also just".split())


def locate(text: str, turns: List[dict]) -> str:
    """The [mm:ss] of the transcript line that shares the most words with a note (rare words count more)."""
    words = {w for w in (x.lower() for x in _WORD.findall(text)) if w not in _COMMON}
    if not words or not turns:
        return clock(turns[0]["start"]) if turns else "0:00"
    seen = {}
    for t in turns:
        for w in set(x.lower() for x in _WORD.findall(t["text"])):
            seen[w] = seen.get(w, 0) + 1
    best, best_score = turns[0], 0.0
    for t in turns:
        line = set(x.lower() for x in _WORD.findall(t["text"]))
        score = sum(1 / seen[w] for w in words & line)
        if score > best_score:
            best, best_score = t, score
    return clock(best["start"])


def said_near(text: str, at: str, turns: List[dict], window: float = 45.0) -> bool:
    """A line within `window` seconds of `at` shares a meaningful word with the note. Models write
    "0:00" or a nearby-looking time for everything; a time with nothing like the note around it is
    replaced by the time of the line the note echoes."""
    words = {w for w in (x.lower() for x in _WORD.findall(text)) if w not in _COMMON and len(w) > 2}
    m, sec = at.split(":")
    t = int(m) * 60 + int(sec)
    for turn in turns:
        if abs(turn["start"] - t) <= window or turn["start"] <= t <= turn.get("end", turn["start"]):
            if words & {x.lower() for x in _WORD.findall(turn["text"])}:
                return True
    return False


def normalize(data: dict, turns: List[dict]) -> dict:
    """Notes in the one shape the app uses, whatever form the model chose: a plain string becomes an
    item, and an item without a usable time gets the time of the line it echoes ("at_found")."""
    def valid_at(at) -> bool:
        return isinstance(at, str) and re.fullmatch(r"[0-9]{1,3}:[0-5][0-9]", at.strip()) is not None

    def item(x, keys):
        if isinstance(x, str):
            x = {keys[0]: x}
        if not isinstance(x, dict):
            return None
        out = {k: str(x.get(k) or "").strip() for k in keys}
        if not out[keys[0]]:
            return None
        if valid_at(x.get("at")) and said_near(" ".join(out.values()), x["at"].strip(), turns):
            out["at"] = x["at"].strip()
        else:
            out["at"] = locate(" ".join(out.values()), turns)
            out["at_found"] = True
        return out

    summary = data.get("summary", "")
    out = {"summary": " ".join(summary) if isinstance(summary, list) else str(summary or "").strip()}
    for key in ("key_points", "decisions"):
        out[key] = [i for i in (item(x, ["text"]) for x in data.get(key) or []) if i]
    if "open_questions" in data:
        out["open_questions"] = [i for i in (item(x, ["text"]) for x in data.get("open_questions") or []) if i]
    actions = []
    for x in data.get("action_items") or []:
        a = item(x, ["what", "who", "when"])
        if a:
            actions.append({"who": a["who"], "what": a["what"], "when": a["when"], "at": a["at"], **({"at_found": True} if a.get("at_found") else {})})
    out["action_items"] = actions
    return out


def normalize_extras(data: dict, turns: List[dict]) -> dict:
    """The second pass in the app's shape, read as leniently as normalize() reads the first."""
    def items(key, field):
        out = []
        for x in data.get(key) or []:
            x = {field: x} if isinstance(x, str) else x
            if not isinstance(x, dict) or not str(x.get(field) or "").strip():
                continue
            text = str(x[field]).strip()
            at = x.get("at")
            if isinstance(at, str) and re.fullmatch(r"[0-9]{1,3}:[0-5][0-9]", at.strip()) and (key == "topics" or said_near(text, at.strip(), turns)):
                out.append({field: text, "at": at.strip()})  # a topic title rarely repeats words: its time is trusted
            else:
                out.append({field: text, "at": locate(text, turns), "at_found": True})
        return out

    main = data.get("main_point", "")
    return {"main_point": " ".join(main) if isinstance(main, list) else str(main or "").strip(),
            "topics": items("topics", "title"), "open_questions": items("open_questions", "text"),
            "next_steps": items("next_steps", "text")}


def glossary_terms(raw) -> List[str]:
    """Parse newline- or comma-separated glossary terms, preserving order without duplicates."""
    if not raw:
        return []
    items = raw if isinstance(raw, (list, tuple)) else re.split(r"[\n,]+", str(raw))
    seen = set()
    out: List[str] = []
    for item in items:
        term = str(item).strip()
        if term and term.lower() not in seen:
            seen.add(term.lower())
            out.append(term)
    return out


def with_glossary(prompt: str, glossary=None) -> str:
    """Append custom glossary instructions to a notes system prompt when terms are provided."""
    terms = glossary_terms(glossary)
    if not terms:
        return prompt
    return (
        f"{prompt}\n\n"
        "Custom glossary (use these exact spellings for product names, technical terms, and team members "
        "when correcting speech-recognition errors):\n- " + "\n- ".join(terms)
    )


def with_speaker_hints(prompt: str, speaker_hints=None) -> str:
    """Append participant name hints so direct-address cues ('Prabhav, can you check this?') help confirm owners."""
    terms = glossary_terms(speaker_hints)
    if not terms:
        return prompt
    return (
        f"{prompt}\n\n"
        "Participant name hints (you may use direct address cues in the transcript such as "
        "\"Prabhav, can you check this?\" together with these names to help confirm who is who or who accepted a task, "
        "but never guess or invent an owner if it is not clearly confirmed):\n- " + "\n- ".join(terms)
    )


def extras(model: NotesModel, turns: List[dict], chunk_minutes: float = 20.0, glossary=None, speaker_hints=None) -> tuple:
    """(main point, topics, open questions, next steps; CallStats). A meeting too long for one call is read
    in parts and the parts' answers are joined (the main point comes from the first part's and the merge)."""
    prompt = with_speaker_hints(with_glossary(EXTRAS, glossary), speaker_hints)
    try:
        data, stats, _ = model.notes(prompt, format_transcript(turns), max_tokens=900)
        return normalize_extras(data, turns), stats
    except ValueError as e:
        if "doesn't fit" not in str(e):
            raise
    total, joined = CallStats(), {"main_point": "", "topics": [], "open_questions": [], "next_steps": []}
    for part in chunks(turns, chunk_minutes):
        data, stats, _ = model.notes(prompt, format_transcript(part), max_tokens=700)
        total.add(stats)
        got = normalize_extras(data, part)
        joined["main_point"] = joined["main_point"] or got["main_point"]
        for key in ("topics", "open_questions", "next_steps"):
            joined[key] += got[key]
    return joined, total


def summarize(
    model: NotesModel,
    turns: List[dict],
    approach: str = "single",
    chunk_minutes: float = 10.0,
    system_prompt: Optional[str] = None,
    glossary=None,
    speaker_hints=None,
) -> Notes:
    prompt = with_speaker_hints(with_glossary(system_prompt or SYSTEM, glossary), speaker_hints)
    if approach == "single":
        data, stats, raw = model.notes(prompt, format_transcript(turns))
        out = normalize(data, turns)
        if system_prompt == CLOUD_SYSTEM or any(k in data for k in ("main_point", "topics", "next_steps")):
            extra = normalize_extras(data, turns)
            for k, v in extra.items():
                if k not in out or not out[k]:
                    out[k] = v
        return Notes(out, stats, [raw])
    if approach != "chunked":
        raise ValueError(approach)
    total, raws, parts = CallStats(), [], []
    for part in chunks(turns, chunk_minutes):
        data, stats, raw = model.notes(prompt, format_transcript(part), max_tokens=900)
        total.add(stats)
        raws.append(raw)
        parts.append({"from": clock(part[0]["start"]), "to": clock(part[-1].get("end", part[-1]["start"])),
                      "notes": normalize(data, part)})
    data, stats, raw = model.notes(with_speaker_hints(with_glossary(MERGE, glossary), speaker_hints), json.dumps(parts, ensure_ascii=False))
    total.add(stats)
    raws.append(raw)
    return Notes(normalize(data, turns), total, raws)


def to_markdown(data: dict, title: Optional[str] = None) -> str:
    """Notes as Markdown for copying or export, in the order the notes page shows them."""
    out = [f"# {title}", ""] if title else []
    if data.get("main_point", "").strip():
        out += ["## Main point", "", data["main_point"].strip(), ""]
    out += ["## Summary", "", data.get("summary", "").strip(), ""]
    if data.get("topics"):
        out += ["## Topics", ""] + [f"- {t['at']} {t['title'].strip()}" for t in data["topics"]] + [""]
    if data.get("decisions"):
        out += ["## Decisions", ""] + [f"- {i['text'].strip()} ({i['at']})" for i in data["decisions"]] + [""]
    if data.get("action_items"):
        out += ["## Action items", ""]
        for a in data["action_items"]:
            who = a["who"].strip() or "Not assigned"
            when = f", by {a['when'].strip()}" if a.get("when", "").strip() else ""
            out.append(f"- {who}: {a['what'].strip()}{when} ({a['at']})")
        out.append("")
    for key, heading in (("open_questions", "Open questions"), ("next_steps", "Next steps"), ("key_points", "Key points")):
        if data.get(key):
            out += [f"## {heading}", ""] + [f"- {i['text'].strip()} ({i['at']})" for i in data[key]] + [""]
    if data.get("numbers"):
        out += ["## Numbers and dates said", ""]
        out += [f"- {n['value']}: \"{n['text'].strip()}\" ({n['speaker']}, {n['at']})" for n in data["numbers"]] + [""]
    return "\n".join(out).rstrip() + "\n"
