"""Text read from the rules reference checkout, for review only.

It is the publisher's text: the gallery shows it beside a picture so the picture can be
judged against what the thing is, and it never goes into a prompt, a concept file or
the game.
"""
from __future__ import annotations

import html
import json
import re

from paths import REFERENCE


def plain(markup: str) -> str:
    """Reference text as plain paragraphs: its inline links keep only their label."""
    text = re.sub(r"@\w+\[[^\]]*\]\{([^}]*)\}", r"\1", markup)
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
