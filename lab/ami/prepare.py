"""Build the AMI meeting test set: one JSON per meeting with turns, the reference summary and audio facts.

    .venv/bin/python -I lab/ami/prepare.py <annotations dir> <out dir> [--audio <audio dir>] [ids...]

<annotations dir> is the unzipped ami_public_manual_1.6.2.zip. Without ids it uses the standard
scenario-only test split (SC): ES2004, ES2014, IS1009, TS3003, TS3007, sessions a to d.
Meetings without an abstractive summary file are skipped.

Writes <out dir>/<id>.json and <out dir>/index.json. Standard library only, so it runs under python -I.

Transcript rules (counts per meeting go into "dropped" in each JSON):
- one turn per transcript segment (segments/<id>.<speaker>.segments.xml), words taken from the
  segment's word range in words/<id>.<speaker>.words.xml; turn start/end are the first word start
  and last word end (the segment's transcriber times only if no word in it has a time)
- dropped markers: <vocalsound> (laugh, cough...), <disfmarker>, <gap>, and any other non-<w> element
- kept: every <w>, including truncated (trunc="true") and mispronounced words, as transcribed
- punctuation tokens (punc="true") are glued to the word before them; one at the start of a turn is dropped
- spelled letters lose their underscores: T_V_ -> TV, L_C_D_ -> LCD
- a segment left with no words (only markers) is dropped
"""

from __future__ import annotations

import json
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

NITE = "{http://nite.sourceforge.net/}"
TEST_SPLIT = [f"{s}{x}" for s in ("ES2004", "ES2014", "IS1009", "TS3003", "TS3007") for x in "abcd"]
SECTIONS = ("abstract", "actions", "decisions", "problems")
ROLES = {"PM": "Project Manager", "ME": "Marketing Expert", "UI": "User Interface Designer", "ID": "Industrial Designer"}
PLACEHOLDER = re.compile(r"^\W*(na|n/a|none)\W*$", re.I)  # "NA." and "*NA*" mean the section is empty
HREF = re.compile(r"^(?P<file>[^#]+)#id\((?P<a>[^)]+)\)(?:\.\.id\((?P<b>[^)]+)\))?$")
STRENGTH = {",": 0, ".": 1, "?": 2}


def parse(path: Path) -> ET.Element:
    raw = path.read_bytes()
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError(f"{path.name}: DTD or entity declarations are not expected here")
    return ET.fromstring(raw)


def num(x: str | None) -> float | None:
    try:
        return float(x) if x not in (None, "") else None
    except ValueError:
        return None


def read_words(path: Path) -> tuple[list, dict]:
    elems = []
    for e in parse(path):
        elems.append({"tag": e.tag.replace(NITE, "nite:"), "id": e.get(f"{NITE}id"), "text": (e.text or "").strip(),
                      "start": num(e.get("starttime")), "end": num(e.get("endtime")),
                      "punc": e.get("punc") == "true", "trunc": e.get("trunc") == "true"})
    return elems, {e["id"]: i for i, e in enumerate(elems)}


def glue(tokens: list, mark: str) -> bool:
    """Attach a punctuation mark to the last token. Two marks in a row (a dropped marker sat between them) keep the stronger one."""
    if not tokens:
        return False
    last = tokens[-1]
    if last and last[-1] in STRENGTH:
        if STRENGTH.get(mark, 0) > STRENGTH[last[-1]]:
            tokens[-1] = last[:-1] + mark
        return True
    tokens[-1] = last + mark
    return True


def build_turns(ann: Path, mid: str, drop: Counter) -> tuple[list, set, int, int]:
    turns, speakers, used, total_words = [], set(), 0, 0
    for wpath in sorted((ann / "words").glob(f"{mid}.*.words.xml")):
        spk = wpath.name.split(".")[1]
        elems, index = read_words(wpath)
        total_words += sum(1 for e in elems if e["tag"] == "w" and not e["punc"])
        covered = set()
        spath = ann / "segments" / f"{mid}.{spk}.segments.xml"
        for seg in parse(spath):
            if seg.tag != "segment":
                continue
            children = seg.findall(f"{NITE}child")
            if len(children) != 1:
                raise ValueError(f"{spath.name}: segment {seg.get(f'{NITE}id')} has {len(children)} children")
            m = HREF.match(children[0].get("href", ""))
            if not m or m["file"] != wpath.name:
                raise ValueError(f"{spath.name}: unexpected href {children[0].get('href')}")
            a, b = index[m["a"]], index[m["b"] or m["a"]]
            tokens, starts, ends = [], [], []
            for i in range(a, b + 1):
                covered.add(i)
                e = elems[i]
                if e["tag"] != "w":
                    drop[e["tag"]] += 1
                    continue
                if e["punc"]:
                    if not glue(tokens, e["text"]):
                        drop["punctuation at turn start"] += 1
                    continue
                tokens.append(e["text"].replace("_", ""))
                drop["kept: truncated words"] += e["trunc"]
                if e["start"] is not None:
                    starts.append(e["start"])
                if e["end"] is not None:
                    ends.append(e["end"])
            if not tokens:
                drop["segments with no words"] += 1
                continue
            start = min(starts) if starts else num(seg.get("transcriber_start"))
            end = max(ends) if ends else num(seg.get("transcriber_end"))
            if not starts or not ends:
                drop["kept: turns timed from segment, not words"] += 1
            turns.append({"speaker": spk, "start": round(start, 3), "end": round(max(end, start), 3), "text": " ".join(tokens)})
            used += len(tokens)
            speakers.add(spk)
        missed = [e for i, e in enumerate(elems) if i not in covered and e["tag"] == "w" and not e["punc"]]
        drop["words outside any segment"] += len(missed)
    turns.sort(key=lambda t: (t["start"], t["end"], t["speaker"]))
    return turns, speakers, used, total_words


def read_summary(path: Path, drop: Counter) -> dict:
    root = parse(path)
    out = {"abstract": "", "actions": [], "decisions": [], "problems": []}
    seen = Counter()
    for sec in root:
        if sec.tag not in SECTIONS:
            raise ValueError(f"{path.name}: unexpected element <{sec.tag}>")
        seen[sec.tag] += 1
        sentences = [" ".join("".join(s.itertext()).split()) for s in sec.iter("sentence")]
        kept = [s for s in sentences if s and not PLACEHOLDER.match(s)]
        drop["summary placeholders (NA)"] += len([s for s in sentences if s and PLACEHOLDER.match(s)])
        if sec.tag == "abstract":
            out["abstract"] = " ".join(filter(None, [out["abstract"], *kept]))
        else:
            out[sec.tag].extend(kept)
    if any(seen[s] != 1 for s in SECTIONS):
        raise ValueError(f"{path.name}: sections {dict(seen)}")
    return out


def read_roles(ann: Path) -> dict:
    roles = {}
    for m in parse(ann / "corpusResources" / "meetings.xml"):
        roles[m.get("observation")] = {
            "roles": {s.get("nxt_agent"): ROLES.get(s.get("role"), s.get("role")) for s in m.iter("speaker")},
            "duration": num(m.get("duration"))}
    return roles


def wav_info(path: Path) -> dict:
    """Read a RIFF/WAVE header by hand (PCM or extensible) and check the data chunk fits in the file."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return {"ok": False, "error": "not a RIFF/WAVE file"}
        riff_size = struct.unpack("<I", head[4:8])[0]
        fmt, data = None, None
        while True:
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid, csize = ch[:4], struct.unpack("<I", ch[4:])[0]
            if cid == b"fmt ":
                body = f.read(csize)
                fmt = struct.unpack("<HHIIHH", body[:16])
                if csize % 2:
                    f.seek(1, 1)
            elif cid == b"data":
                data = (f.tell(), csize)
                f.seek(csize + csize % 2, 1)
            else:
                f.seek(csize + csize % 2, 1)
    if not fmt or not data:
        return {"ok": False, "error": "missing fmt or data chunk"}
    tag, channels, rate, byte_rate, block, bits = fmt
    errors, notes = [], []
    if tag not in (1, 0xFFFE):
        errors.append(f"format tag {tag:#x} is not PCM")
    if not rate or block != channels * bits // 8 or byte_rate != rate * block:
        errors.append("inconsistent fmt fields")
    if data[0] + data[1] > size:
        errors.append(f"data chunk runs {data[0] + data[1] - size} bytes past the end of the file")
    if riff_size + 8 != size:
        notes.append(f"RIFF size {riff_size + 8} != file size {size}")
    frames = min(data[1], max(0, size - data[0])) // block if block else 0
    return {"ok": not errors, "sample_rate": rate, "channels": channels, "bits": bits,
            "duration_sec": round(frames / rate, 3) if rate else None, "bytes": size, "errors": errors, "notes": notes}


def main(argv: list) -> int:
    args, audio_dir = [], None
    it = iter(argv)
    for a in it:
        if a == "--audio":
            audio_dir = Path(next(it)).expanduser()
        else:
            args.append(a)
    ann, out = Path(args[0]).expanduser(), Path(args[1]).expanduser()
    ids = args[2:] or TEST_SPLIT
    out.mkdir(parents=True, exist_ok=True)
    meta = read_roles(ann)
    index, totals = [], Counter()
    for mid in ids:
        summ = ann / "abstractive" / f"{mid}.abssumm.xml"
        if not summ.exists():
            print(f"{mid}: no abstractive summary, skipped")
            continue
        drop = Counter()
        turns, speakers, used, total_words = build_turns(ann, mid, drop)
        summary = read_summary(summ, drop)
        transcript_end = max(t["end"] for t in turns)
        rec = {"id": mid}
        audio = None
        if audio_dir:
            wav = audio_dir / f"{mid}.Mix-Headset.wav"
            if wav.exists():
                audio = {"file": wav.name, **wav_info(wav)}
        use_audio = bool(audio and audio.get("ok"))
        rec["duration_sec"] = audio["duration_sec"] if use_audio else round(transcript_end, 3)
        rec["duration_source"] = "audio" if use_audio else "transcript (last word end)"
        rec["transcript_end_sec"] = round(transcript_end, 3)
        rec["speakers"] = sorted(speakers)
        rec["roles"] = {k: v for k, v in sorted(meta.get(mid, {}).get("roles", {}).items()) if k in speakers}
        rec["words"] = used
        rec["turns"] = turns
        rec["summary"] = summary
        rec["audio"] = audio
        rec["dropped"] = {k: v for k, v in sorted(drop.items()) if not k.startswith("kept: ")}
        rec["kept_notes"] = {k[6:]: v for k, v in sorted(drop.items()) if k.startswith("kept: ")}
        rec["source"] = "AMI Meeting Corpus, manual annotations v1.6.2 (CC BY 4.0 per the LICENCE.txt in that zip)"
        (out / f"{mid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        gap = round(audio["duration_sec"] - transcript_end, 2) if use_audio else None
        index.append({"id": mid, "minutes": round(rec["duration_sec"] / 60, 1), "speakers": len(speakers),
                      "words": used, "turns": len(turns), "actions": len(summary["actions"]),
                      "decisions": len(summary["decisions"]), "problems": len(summary["problems"]),
                      "audio": (f"ok, {audio['sample_rate']} Hz, {audio['channels']} ch" if use_audio
                                else ("bad: " + "; ".join(audio.get("errors") or [audio.get("error", "")]) if audio else "missing")),
                      "audio_minus_transcript_end_sec": gap,
                      "metadata_duration_sec": meta.get(mid, {}).get("duration")})
        totals.update(drop)
        if used + drop["words outside any segment"] != total_words:
            print(f"{mid}: word count mismatch: {used} in turns + {drop['words outside any segment']} outside != {total_words}")
    overview = {"split": "AMI scenario-only test (SC)" if ids == TEST_SPLIT else "custom", "meetings": index,
               "dropped_total": {k: v for k, v in sorted(totals.items()) if not k.startswith("kept: ")},
               "kept_total": {k[6:]: v for k, v in sorted(totals.items()) if k.startswith("kept: ")}}
    (out / "index.json").write_text(json.dumps(overview, indent=1), encoding="utf-8")
    for r in index:
        print(f"{r['id']}  {r['minutes']:5.1f} min  {r['speakers']} spk  {r['words']:5d} words  {r['turns']:4d} turns  "
              f"A{r['actions']} D{r['decisions']} P{r['problems']}  audio: {r['audio']}  gap: {r['audio_minus_transcript_end_sec']}")
    print("dropped/kept counts:", dict(sorted(totals.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
