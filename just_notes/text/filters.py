"""Text filters every AI result goes through, copied from Just Talk (just_talk/ai/gemini.py).

Notes must read like a person wrote them: no stretched hesitation sounds, no em dashes used as
punctuation, and a spoken web address left as it was said.
"""

from __future__ import annotations

import re


_DASH = re.compile(r"[ \t]*[—–][ \t]*")


_FILLER = re.compile(
    # Forms that are also real words only match lowercase or a capital first letter: AAA (batteries),
    # OOO (out of office), MM/DD, UM, HM. Not inside "uh-huh". Kriti writes "umm" as उम् or उम्म.
    r"(?:(?<![-'’])\b(?:(?-i:[Uu]m+)|(?-i:[Uu]h+m*)|(?-i:[Ee]rm)|ah{2,}|(?-i:[Aa]a+h*)|oh{2,}|(?-i:[Oo]o+h*)"
    r"|(?-i:[Hh]m+)|(?<!\d )(?<!\d)(?-i:[Mm]m+))\b(?![-'’])"
    r"|\b(?-i:er)\b"
    r"|(?<![\u0900-\u097F])(?:उम्म*|अहह+|हम्म+|अँ)(?![\u0900-\u097F]))[ \t]*,?",
    re.IGNORECASE,
)


def without_fillers(text: str) -> str:
    """Stretched hesitation sounds (umm, ahhh, hmm, उम्म) are never wanted in typed text.
    Plain "oh"/"ah", "5 mm" and the ER stay. Only lines with a filler are touched, so code
    indentation, spacing and bullet lists elsewhere stay exactly as they were."""
    if not _FILLER.search(text):
        return text
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not _FILLER.search(line):
            continue
        indent = line[: len(line) - len(line.lstrip(" \t"))]
        body = line[len(indent):]
        at_start = bool(_FILLER.match(body))
        body = _FILLER.sub("", body)
        body = re.sub(r"[ \t]{2,}", " ", body)
        body = re.sub(r"[ \t]+([,.!?;:।])", r"\1", body)
        body = re.sub(r",[ \t]*,", ",", body)
        body = re.sub(r"^[ \t]*,?[ \t]*", "", body).rstrip(" \t")
        if at_start:
            body = body[:1].upper() + body[1:]
        lines[i] = indent + body
    return "\n".join(lines)


_TLDS = ("com|org|net|io|dev|app|ai|co|np|in|uk|us|edu|gov|me|info|xyz|gg|tv|ly|so|sh|to|it|de|fr|au|ca|"
         "jp|cn|ru|br|nz|es|nl|se|ch|biz|tech|site|online|store|blog|page|cloud|link|live|news|pro|fm|eu|sg|"
         "lk|bd|pk|id|my|ph|kr|tw|hk|za|ae|sa|ie|pl|pt|be|dk|fi|no|at|gr|tr|ua|vn|th|mx|ar|cl")
# A real address: a scheme, www., an email, or a known ending (".com", ".com.np"). "Node.js", "U.S."
# and "i.e." have dots too and are ordinary words.
_WEB_ADDRESS = re.compile(
    rf"^(?:https?://\S+|www\.\S+|[\w.%+-]+@[\w-]+(?:\.[\w-]+)+|(?:[a-z0-9-]+\.)+(?:{_TLDS})(?:\.[a-z]{{2}})?(?::\d+)?(?:/\S*)?)\.?$",
    re.IGNORECASE,
)


def is_web_address(text: str) -> bool:
    """The whole dictation is a URL, domain or email ("youtube.com"): type it as is. The AI
    cleanup made it "YouTube.com." which an address bar can't open."""
    return bool(_WEB_ADDRESS.match(text.strip()))


def without_ai_dashes(text: str) -> str:
    """Em/en dashes as punctuation read as AI-written; people dictating don't say them.
    "fast — and cheap" -> "fast, and cheap"; a dash starting a line becomes a "- " bullet.
    Ranges stay: "10–20", "10 – 20", "Mon–Fri" (an unspaced en dash joins two words)."""

    def plain(m: re.Match) -> str:
        before, after = text[m.start() - 1 : m.start()], text[m.end() : m.end() + 1]
        if before.isdigit() and after.isdigit():
            return m.group(0)
        if m.start() == 0 or before == "\n":
            return "- "
        if m.group(0) == "–" and before.isalnum() and after.isalnum():
            return m.group(0)
        return " " if before in ":;,(" else ", "  # "Note: — x" -> "Note: x", not "Note:, x"

    out = _DASH.sub(plain, text)
    out = re.sub(r",[ \t]*([,.!?;:])", r"\1", out)
    return re.sub(r",[ \t]*$", "", out, flags=re.MULTILINE)


def light_local_cleanup(raw_text: str) -> str:
    """Formatting applied locally when no AI model is used or its answer was rejected:
    capitalizes the start, trims obvious filler words, ends with a period or a danda."""
    text = raw_text.strip()
    if not text:
        return ""

    # Remove obvious leading filler words (including repeated like "um uh")
    while True:
        new_text = re.sub(r"^(?:um|uh|er|ah|like)[,\s]+", "", text, flags=re.IGNORECASE)
        if new_text == text:
            break
        text = new_text

    # Remove mid-sentence stutter fillers
    text = without_fillers(text)

    # Check if the entire text is a standalone URL, domain, or email
    if is_web_address(text):
        # Strip trailing period and normalize to lowercase
        text = text.rstrip(".")
        if not text.startswith("http"):
            text = text.lower()
        return text

    # Capitalize first character
    if text:
        text = text[0].upper() + text[1:]

    # If sentence ends with a domain/URL or email, strip trailing dot and do not append a period
    if re.search(r"(?:https?://\S+|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}|[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.[a-zA-Z]{2,}(?:/[^\s]*)?)\.?$", text):
        text = re.sub(r"(\b(?:https?://\S+|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}|[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.[a-zA-Z]{2,}(?:/[^\s]*)?))\.$", r"\1", text)
        return text.strip()

    # Ensure punctuation at end if missing (a danda for Nepali, never "।.")
    if text and text[-1] not in ".!?।॥":
        text += "।" if "ऀ" <= text[-1] <= "ॿ" else "."
    return text.strip()
