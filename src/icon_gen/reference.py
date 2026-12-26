"""Text read from the rules reference checkout, for review only.

It is the publisher's text: the gallery shows it beside a picture so the picture can be
judged against what the thing is, and it never goes into a prompt, a concept file or
the game.
"""
from __future__ import annotations

import functools
import html
import json
import re

from paths import REFERENCE

SAVES = ("fortitude", "reflex", "will")


@functools.cache
def _strings() -> dict:
    path = REFERENCE / "static" / "lang" / "en.json" if REFERENCE else None
    return json.loads(path.read_text()) if path and path.is_file() else {}


def _localized(match: re.Match) -> str:
    """The text a `@Localize[PF2E.condition.sickened.rules]` stands for: some records
    hold only that key. Empty for a key the language file does not have."""
    node: object = _strings()
    for step in match[1].split("."):
        node = node.get(step) if isinstance(node, dict) else None
    return node if isinstance(node, str) else ""


def _check(match: re.Match) -> str:
    """`@Check[flat|dc:5]` as "DC 5 flat check", `@Check[reflex|dc:20|basic]` as "DC 20
    basic Reflex save"."""
    kind, *options = match[1].split("|")
    dc = next((o.removeprefix("dc:") for o in options if re.fullmatch(r"dc:\d+", o)), "")
    save = kind in SAVES
    return " ".join(x for x in (
        f"DC {dc}" if dc else "", "basic" if "basic" in options else "",
        kind.capitalize() if save else kind.replace("-", " "), "save" if save else "check") if x)


def plain(markup: str) -> str:
    """Reference text as plain paragraphs: its inline links keep only their label."""
    text = re.sub(r"@Localize\[([^\]]*)\]", _localized, markup)
    # The word after an unlabelled check is often already in the prose ("... check").
    text = re.sub(r"@Check\[([^\]]*)\](?!\{)(?: (?:check|save)\b)?", _check, text)
    text = re.sub(r"@\w+\[[^\]]*\]\{([^}]*)\}", r"\1", text)
    text = re.sub(r"@\w+\[[^\]]*?([^.\]]+)\]", r"\1", text)
    text = re.sub(r"</p>|<br\s*/?>|</li>|</h\d>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return "\n\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def condition(key: str) -> str:
    """What the reference says a condition does; empty for one the game invented, or
    with no reference checkout."""
    if REFERENCE is None:
        return ""
    path = REFERENCE / "packs" / "pf2e" / "conditions" / f"{key.replace('_', '-')}.json"
    if not path.is_file():
        return ""
    return plain(json.loads(path.read_text()).get("system", {}).get("description", {}).get("value", ""))
